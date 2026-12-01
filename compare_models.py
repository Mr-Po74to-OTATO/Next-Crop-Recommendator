"""Compare KNN (main model) with four baseline models on identical splits.

Run:  python compare_models.py
Out:  results/cv_folds.csv      one row per model per CV fold
      results/test_results.csv  one row per model on the held-out test set
"""
import time
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, top_k_accuracy_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from train_model import DATA, FEATURES, SEED, TARGET, load_and_validate

OUT = Path(__file__).parent / "results"


def models():
    """Every model sits in the same pipeline shape (scaler + classifier).
    KNN uses the settings tuned in train_model.py; the others use
    standard defaults."""
    clfs = {
        "KNN (main)": KNeighborsClassifier(n_neighbors=5, weights="distance",
                                           metric="manhattan"),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=SEED),
        "Logistic Regression": LogisticRegression(max_iter=5000),
        "Decision Tree": DecisionTreeClassifier(random_state=SEED),
        "Naive Bayes": GaussianNB(),
    }
    return {n: Pipeline([("scaler", StandardScaler()), ("clf", c)]) for n, c in clfs.items()}


def score(model, X, y):
    pred = model.predict(X)
    proba = model.predict_proba(X)
    return {
        "accuracy": accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro"),
        "top3_accuracy": top_k_accuracy_score(y, proba, k=3, labels=model.classes_),
    }


def main():
    df = load_and_validate(DATA)
    X, y = df[FEATURES], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X_tr, y_tr))

    fold_rows, test_rows = [], []
    for name, model in models().items():
        for k, (a, b) in enumerate(folds, start=1):
            model.fit(X_tr.iloc[a], y_tr.iloc[a])
            fold_rows.append({"model": name, "fold": k,
                              **score(model, X_tr.iloc[b], y_tr.iloc[b])})
        t0 = time.perf_counter()
        model.fit(X_tr, y_tr)
        fit_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        test = score(model, X_te, y_te)
        pred_ms = (time.perf_counter() - t0) / len(X_te) * 1000
        test_rows.append({"model": name, **test,
                          "fit_seconds": fit_s, "predict_ms_per_row": pred_ms})
        print(f"{name:20s} test macro F1 = {test['macro_f1']:.4f}")

    OUT.mkdir(exist_ok=True)
    pd.DataFrame(fold_rows).round(6).to_csv(OUT / "cv_folds.csv", index=False)
    pd.DataFrame(test_rows).round(6).to_csv(OUT / "test_results.csv", index=False)
    print(f"Saved CSVs to {OUT}")


if __name__ == "__main__":
    main()
