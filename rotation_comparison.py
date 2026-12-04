"""How each model's scores behave under the soft rotation penalty.

Run:  python rotation_comparison.py
Previous crops are annual crops only (perennials are not rotated).
Out:  results/rotation_rows.csv     one row per model x scenario x test row
      results/rotation_summary.csv  averages per model x scenario
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split

from compare_models import models
from recommender import ANNUAL_CROPS, apply_rotation, knn_scores
from train_model import DATA, FEATURES, SEED, TARGET, load_and_validate

OUT = Path(__file__).parent / "results"


def main():
    df = load_and_validate(DATA)
    X, y = df[FEATURES], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)
    rng = np.random.default_rng(SEED)

    score_sets, calib = {}, []
    for name, m in models().items():
        m.fit(X_tr, y_tr)
        score_sets[name] = (m.classes_, m.predict_proba(X_te))
    knn = models()["KNN (main)"].fit(X_tr, y_tr)
    bundle = {"pipeline": knn, "features": FEATURES,
              "train_X": X_tr.reset_index(drop=True), "train_y": y_tr.reset_index(drop=True)}
    score_sets["KNN blended (app score)"] = (knn.classes_, knn_scores(bundle, X_te))

    rows = []
    y_true = y_te.to_numpy()
    random_prev = rng.choice(ANNUAL_CROPS, size=len(y_te))
    for name, (classes, P) in score_sets.items():
        onehot = (y_true[:, None] == classes[None, :]).astype(float)
        calib.append({"model": name,
                      "log_loss": log_loss(y_true, np.clip(P, 1e-6, 1), labels=classes),
                      "brier": float(((P - onehot) ** 2).sum(axis=1).mean())})
        for scenario, prevs in [("repeat_true_crop", y_true), ("random_previous", random_prev)]:
            for i in range(len(P)):
                if prevs[i] not in ANNUAL_CROPS:
                    continue  # rotation applies to annual previous crops only
                base = pd.Series(P[i], index=classes)
                final, _ = apply_rotation(base, prevs[i])
                b3 = base.nlargest(3)
                f3 = final.nlargest(3)
                rows.append({
                    "model": name, "scenario": scenario, "row": i,
                    "true_crop": y_true[i], "previous": prevs[i],
                    "base_top1_score": b3.iloc[0], "base_2nd_score": b3.iloc[1],
                    "base_3rd_score": b3.iloc[2],
                    "nonzero_scores": int((base > 0.001).sum()),
                    "previous_base_rank": int((base > base[prevs[i]]).sum()) + 1,
                    "previous_final_rank": int((final > final[prevs[i]]).sum()) + 1,
                    "top1_changed": b3.index[0] != f3.index[0],
                    "top3_set_changed": set(b3.index) != set(f3.index),
                    "top3_order_changed": list(b3.index) != list(f3.index),
                    "true_in_final_top3": y_true[i] in f3.index,
                })

    OUT.mkdir(exist_ok=True)
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "rotation_rows.csv", index=False)
    s = r.groupby(["model", "scenario"], sort=False).agg(
        mean_top1=("base_top1_score", "mean"), mean_2nd=("base_2nd_score", "mean"),
        mean_3rd=("base_3rd_score", "mean"), mean_nonzero=("nonzero_scores", "mean"),
        top1_changed=("top1_changed", "mean"), top3_set_changed=("top3_set_changed", "mean"),
        top3_order_changed=("top3_order_changed", "mean"),
        true_in_top3=("true_in_final_top3", "mean")).reset_index()
    s = s.merge(pd.DataFrame(calib), on="model")
    s.round(4).to_csv(OUT / "rotation_summary.csv", index=False)
    print(s.round(3).to_string())


if __name__ == "__main__":
    main()
