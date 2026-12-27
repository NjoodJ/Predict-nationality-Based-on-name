import argparse

import joblib

from config import MODEL_DIR


def predict(names, top_k=3):
    model = joblib.load(MODEL_DIR / "nationality_model.joblib")
    cleaned = [name.strip().lower() for name in names]

    if not hasattr(model, "predict_proba"):
        return [(name, [(label, None)]) for name, label in zip(names, model.predict(cleaned))]

    probabilities = model.predict_proba(cleaned)
    classes = model.classes_
    results = []

    for name, row in zip(names, probabilities):
        ranked = sorted(zip(classes, row), key=lambda item: item[1], reverse=True)[:top_k]
        results.append((name, ranked))

    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--top-k", type=int, default=3)
    args = ap.parse_args()

    for name, ranked in predict(args.names, args.top_k):
        guesses = " | ".join(f"{label} {prob:.0%}" if prob is not None else label for label, prob in ranked)
        print(f"{name:<15} {guesses}")


if __name__ == "__main__":
    main()
