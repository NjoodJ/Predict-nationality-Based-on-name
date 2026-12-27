<p align="center"><img src="assets/banner.png" width="100%"></p>

# Predict Nationality from Name

Classifying a person's likely nationality from their first name or family name, using character n-gram features and linear models.

<p align="center">
  <img width="400" height="400" src=https://github.com/NjoodJ/Predict-nationality-Based-on-name/assets/93571826/0d6ce2fd-02d0-48ed-83d3-7cab0a4fb18b>
</p>

---

## Overview

A name carries strong spelling patterns: `-ova` and `-enko` for Russian, `Al-` for Saudi, `-moto` and `-ko` for Japanese. The first version of this project used word-level counts, which treat every name as one token. A name the model has never seen becomes an empty vector, so the model falls back to the most common class.

This version reads names as **character n-grams** (1–4 characters inside word boundaries), so an unseen name is still classified by its parts.

---

## Pipeline

```mermaid
flowchart LR
    A[names-by-nationality.csv] --> B[lowercase · strip<br/>drop duplicate pairs]
    B --> C[stratified 80/20 split]
    C --> D[char_wb 1–4 grams<br/>TF-IDF]
    D --> E1[Naive Bayes]
    D --> E2[Logistic Regression]
    C --> W[word counts<br/>original baseline] --> E0[Naive Bayes]
    E0 & E1 & E2 --> F{5-fold CV<br/>macro F1}
    F --> G[best model → test set]
    G --> H[(confusion matrix<br/>top-k accuracy<br/>model.joblib)]

    style F fill:#6a3fb5,color:#fff
```

---

## Project Structure

```
Predict-nationality-Based-on-name/
│
├── train.py
├── predict.py
├── config.py
├── Nationality-NB.ipynb
├── requirements.txt
├── README.md
│
├── data/
│   └── names-by-nationality.csv
│
└── assets/
    ├── confusion_matrix.png
    └── results.json
```

---

## Data

| Property | Value |
|----------|-------|
| File | `data/names-by-nationality.csv` |
| Columns | `name` · `sex` · `nationality` |
| Rows | 3,709 (3,614 after removing exact duplicates) |
| Classes | 8 |

| Nationality | Names |
|-------------|-------|
| Japanese | 622 |
| American | 612 |
| French | 584 |
| Indian | 576 |
| African | 520 |
| German | 334 |
| Saudi | 319 |
| Russian | 142 |

<p align="center">
  <img width="600" height="400" src=https://github.com/NjoodJ/Predict-nationality-Based-on-name/assets/93571826/ba21058f-163b-447a-87ae-ce9693fd2d9b>
</p>

Duplicates are removed **before** splitting, so the same name never appears in both train and test.

---

## Method

| Step | Detail |
|------|--------|
| Cleaning | Lowercase, strip spaces, drop duplicate (name, nationality) pairs |
| Split | 80 / 20 stratified train–test split, `random_state=42` |
| Model selection | 5-fold stratified cross-validation on the training set, scored by macro F1 |
| Final check | Best model evaluated once on the held-out test set |

Three models are compared:

| Model | Features | Classifier |
|-------|----------|-----------|
| `word_count_nb` | Word counts (original approach) | Multinomial Naive Bayes |
| `char_ngram_nb` | Character 1–4 grams, TF-IDF | Multinomial Naive Bayes |
| `char_ngram_logreg` | Character 1–4 grams, TF-IDF (sublinear) | Logistic Regression |

---

## Results

Held-out test set: 723 names.

| Model | CV Macro F1 | Test Accuracy | Test Macro F1 |
|-------|-------------|---------------|---------------|
| `word_count_nb` | 0.153 ± 0.003 | 0.228 | 0.156 |
| `char_ngram_nb` | 0.637 ± 0.013 | 0.700 | 0.663 |
| **`char_ngram_logreg`** | **0.669 ± 0.014** | **0.700** | **0.681** |

<p align="center"><img width="560" src="assets/model_comparison.png"></p>

**Top-k accuracy** (the true nationality is among the model's k most likely answers):

| Top-1 | Top-2 | Top-3 |
|-------|-------|-------|
| 70.0% | 84.6% | **91.6%** |

Many names really are shared across countries, so a ranked short list is often the honest output. `predict.py` prints the top 3 with probabilities.

I also tried linear SVMs, Complement Naive Bayes, longer n-grams (up to 6) and word + character unions. None beat 71% cross-validated accuracy, which suggests the limit is the information in a single name, not the model.

Per-class results for the best model:

| Class | Precision | Recall | F1 |
|-------|-----------|--------|----|
| Saudi | 1.000 | 0.911 | 0.953 |
| Japanese | 0.828 | 0.888 | 0.857 |
| French | 0.672 | 0.786 | 0.724 |
| Indian | 0.691 | 0.739 | 0.714 |
| American | 0.656 | 0.689 | 0.672 |
| African | 0.573 | 0.490 | 0.528 |
| German | 0.552 | 0.478 | 0.512 |
| Russian | 0.769 | 0.357 | 0.488 |

<p align="center">
  <img width="600" src="assets/confusion_matrix.png">
</p>

**Reading the results:**
- Saudi and Japanese names have the most distinctive spelling patterns and score highest.
- German names are often confused with French and American names, which share many first names.
- Russian is the smallest class (142 names), and its recall is the lowest.

---

## Installation & Running

```bash
conda create -n nationality python=3.11 -y
conda activate nationality

pip install -r requirements.txt

python train.py
```

---

## CLI Runner

```bash
python predict.py Kozakura Abdullah Natasha Braun
```

```
Kozakura        japanese 93% | african 4% | indian 1%
Abdullah        saudi 72% | american 16% | african 5%
Natasha         russian 74% | indian 12% | american 5%
Braun           german 43% | american 26% | indian 11%
```

---

## Limitations

- "African" covers a whole continent and "American" covers names of many origins, so these labels are broad by design.
- A name alone is a weak signal: many names are shared across countries.
- The model predicts the dataset's labels, not a person's actual nationality or identity. It should not be used to make decisions about people.

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Features | scikit-learn `TfidfVectorizer` (char_wb n-grams) |
| Models | Multinomial Naive Bayes · Logistic Regression |
| Evaluation | Stratified K-Fold · classification report · confusion matrix |
| Visualization | Matplotlib · Seaborn |
