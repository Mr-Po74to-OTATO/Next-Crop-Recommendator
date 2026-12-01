"""Out-of-range stress test.

Each held-out test row is copied, and ONE feature is replaced with an extreme
value (lowest possible, dataset min/max, or above the dataset max). We record
whether each model's answer changes, how confident it is, and how far the
input is from any real record.

There is no ground truth for values outside the dataset, so "flip rate" means
"the answer changed from the row's real crop", not "the answer is wrong".

Run:  python stress_test.py
Out:  results/stress_rows.csv, results/stress_summary.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from compare_models import models
from recommender import knn_scores
from train_model import DATA, FEATURES, SEED, TARGET, load_and_validate

OUT = Path(__file__).parent / "results"
# Physical limits of each measurement (None = no hard upper limit)
LOWEST_POSSIBLE = {"N": 0, "P": 0, "K": 0, "temperature": 0, "humidity": 0,
                   "ph": 0, "rainfall": 0}
PHYSICAL_MAX = {"humidity": 100, "ph": 14}


def levels(X: pd.DataFrame, f: str) -> dict:
    lo, hi = X[f].min(), X[f].max()
    out = {"lowest_possible": LOWEST_POSSIBLE[f], "data_min": lo, "data_max": hi}
    for mult in (1.25, 1.5, 2, 3):
        v = hi * mult
        if f in PHYSICAL_MAX:
            v = min(v, PHYSICAL_MAX[f])
        out[f"{mult}x_max"] = v
    return out


def nearest_distance(scaler, train_Z, X):
    """Manhattan distance (scaled units) to the closest real record."""
    Z = scaler.transform(X[FEATURES])
    return np.array([np.abs(train_Z - z).sum(axis=1).min() for z in Z])


def main():
    df = load_and_validate(DATA)
    X, y = df[FEATURES], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)
    X_te = X_te.reset_index(drop=True)
    y_true = y_te.to_numpy()

    fitted = {n: m.fit(X_tr, y_tr) for n, m in models().items()}
    knn = fitted["KNN (main)"]
    bundle = {"pipeline": knn, "features": FEATURES,
              "train_X": X_tr.reset_index(drop=True),
              "train_y": y_tr.reset_index(drop=True)}
    scaler = knn[0]
    train_Z = scaler.transform(X_tr)
    # Novelty threshold: 99th percentile of distances for normal test rows
    clean_dist = nearest_distance(scaler, train_Z, X_te)
    threshold = float(np.percentile(clean_dist, 99))

    def all_scores(Xs):
        res = {n: (m.classes_, m.predict_proba(Xs)) for n, m in fitted.items()}
        res["KNN blended (app score)"] = (knn.classes_, knn_scores(bundle, Xs))
        return res

    rows = []
    for f in FEATURES:
        for level, value in levels(X, f).items():
            Xs = X_te.copy()
            Xs[f] = value
            dist = nearest_distance(scaler, train_Z, Xs)
            for name, (classes, P) in all_scores(Xs).items():
                pred = classes[P.argmax(axis=1)]
                for i in range(len(Xs)):
                    rows.append({
                        "feature": f, "level": level, "value": round(float(value), 3),
                        "model": name, "row": i, "true_crop": y_true[i],
                        "pred": pred[i], "top_score": float(P[i].max()),
                        "changed": pred[i] != y_true[i],
                        "nearest_dist": dist[i], "flagged_unusual": dist[i] > threshold,
                    })

    OUT.mkdir(exist_ok=True)
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "stress_rows.csv", index=False)
    s = (r.groupby(["model", "feature", "level"], sort=False)
          .agg(value=("value", "first"), flip_rate=("changed", "mean"),
               mean_top_score=("top_score", "mean"),
               most_common_pred=("pred", lambda p: p.mode().iloc[0]),
               share_most_common=("pred", lambda p: p.value_counts(normalize=True).iloc[0]),
               flagged_unusual=("flagged_unusual", "mean"))
          .reset_index())
    s.round(4).to_csv(OUT / "stress_summary.csv", index=False)
    print(f"Novelty threshold (99th pct of clean test distances): {threshold:.3f}")
    print(f"Saved {len(r)} rows")


if __name__ == "__main__":
    main()
