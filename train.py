import argparse
import json

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from config import ASSETS_DIR, CV_FOLDS, DATA_PATH, MODEL_DIR, RANDOM_STATE, TEST_SIZE


def load_data(path=DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["name"] = df["name"].str.strip().str.lower()
    df["nationality"] = df["nationality"].str.strip().str.lower()

    before = len(df)
    df = df.dropna(subset=["name", "nationality"]).drop_duplicates(subset=["name", "nationality"])
    print(f"Rows: {before} | after removing duplicates: {len(df)}")

    return df


def build_models() -> dict:
    return {
        "word_count_nb": Pipeline([
            ("vectorizer", CountVectorizer()),
            ("model",      MultinomialNB()),
        ]),
        "char_ngram_nb": Pipeline([
            ("vectorizer", TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4))),
            ("model",      MultinomialNB(alpha=0.1)),
        ]),
        "char_ngram_logreg": Pipeline([
            ("vectorizer", TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4), sublinear_tf=True)),
            ("model",      LogisticRegression(C=10, max_iter=2000)),
        ]),
    }


def save_confusion_matrix(model, x_test, y_test, path):
    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay.from_estimator(
        model, x_test, y_test,
        normalize="true",
        values_format=".2f",
        cmap="Purples",
        ax=ax,
        xticks_rotation=45,
    )
    ax.set_title("Confusion matrix (normalized by true class)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA_PATH))
    args = ap.parse_args()

    print("=" * 60)
    print("  Nationality from Name — Training")
    print("=" * 60)

    df = load_data(args.data)
    x_train, x_test, y_train, y_test = train_test_split(
        df["name"], df["nationality"],
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df["nationality"],
    )

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    results = {}

    for name, model in build_models().items():
        cv_scores = cross_val_score(model, x_train, y_train, cv=cv, scoring="f1_macro")
        model.fit(x_train, y_train)
        predictions = model.predict(x_test)

        results[name] = {
            "cv_macro_f1_mean": round(float(cv_scores.mean()), 3),
            "cv_macro_f1_std":  round(float(cv_scores.std()), 3),
            "test_accuracy":    round(float(accuracy_score(y_test, predictions)), 3),
            "test_macro_f1":    round(float(f1_score(y_test, predictions, average="macro")), 3),
        }

        print(f"{name:<20} cv macro-F1 {cv_scores.mean():.3f} ± {cv_scores.std():.3f} "
              f"| test acc {results[name]['test_accuracy']:.3f} "
              f"| test macro-F1 {results[name]['test_macro_f1']:.3f}")

    best_name = max(results, key=lambda key: results[key]["cv_macro_f1_mean"])
    best_model = build_models()[best_name].fit(x_train, y_train)

    print("=" * 60)
    print(f"Best model (by CV): {best_name}")
    print("=" * 60)
    print(classification_report(y_test, best_model.predict(x_test), digits=3))

    probabilities = best_model.predict_proba(x_test)
    ranked = np.argsort(probabilities, axis=1)[:, ::-1]
    true_index = np.searchsorted(best_model.classes_, y_test.to_numpy())
    top_k = {f"top_{k}_accuracy": round(float(np.mean([t in row[:k] for t, row in zip(true_index, ranked)])), 3)
             for k in (1, 2, 3)}
    results[best_name].update(top_k)
    print("Top-k accuracy: " + " | ".join(f"{key} {value:.3f}" for key, value in top_k.items()))

    save_confusion_matrix(best_model, x_test, y_test, ASSETS_DIR / "confusion_matrix.png")
    joblib.dump(best_model, MODEL_DIR / "nationality_model.joblib")
    (ASSETS_DIR / "results.json").write_text(json.dumps({"best_model": best_name, "models": results}, indent=2))

    print(f"Saved : {MODEL_DIR / 'nationality_model.joblib'}")
    print(f"Saved : {ASSETS_DIR / 'confusion_matrix.png'}")


if __name__ == "__main__":
    main()
