"""Train the KNN crop recommender and save it for the Streamlit app.

Run once:  python train_model.py
Output:    model/knn_pipeline.joblib  (pipeline + training data + metrics)
"""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report, f1_score,
                             top_k_accuracy_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from recommender import knn_scores

BASE = Path(__file__).parent
DATA = BASE / "data" / "Crop_recommendation.csv"
OUT = BASE / "model" / "knn_pipeline.joblib"
FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
TARGET = "label"
SEED = 42


def load_and_validate(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = set(FEATURES + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    before = len(df)
    df = df.dropna().drop_duplicates()
    df[TARGET] = df[TARGET].str.strip().str.lower()
    print(f"Rows: {before} -> {len(df)} after cleaning; crops: {df[TARGET].nunique()}")
    return df


def main() -> None:
    df = load_and_validate(DATA)
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )

    # Scaler sits inside the pipeline, so it is fitted on training folds only
    # and the app applies the exact same scaling.
    pipe = Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier())])
    grid = {
        # k starts at 5 so the vote-share probabilities are not all-or-nothing
        "knn__n_neighbors": [5, 7, 9, 11, 15, 21],
        "knn__weights": ["uniform", "distance"],
        "knn__metric": ["euclidean", "manhattan"],
    }
    search = GridSearchCV(
        pipe, grid, cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
        scoring="f1_macro", n_jobs=-1,
    )
    search.fit(X_train, y_train)
    model = search.best_estimator_

    pred = model.predict(X_test)
    # Evaluate the app's match score (KNN vote + per-crop similarity) too.
    tmp = {"pipeline": model, "features": FEATURES,
           "train_X": X_train.reset_index(drop=True),
           "train_y": y_train.reset_index(drop=True)}
    score = knn_scores(tmp, X_test)
    score_pred = model.classes_[score.argmax(axis=1)]
    metrics = {
        "best_params": {k.replace("knn__", ""): v for k, v in search.best_params_.items()},
        "cv_macro_f1": round(float(search.best_score_), 4),
        "test_accuracy": round(float(accuracy_score(y_test, pred)), 4),
        "test_macro_f1": round(float(f1_score(y_test, pred, average="macro")), 4),
        "app_score_macro_f1": round(float(f1_score(y_test, score_pred, average="macro")), 4),
        "app_score_top3_accuracy": round(float(
            top_k_accuracy_score(y_test, score, k=3, labels=model.classes_)), 4),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
    }
    print(classification_report(y_test, pred, digits=3))
    print(json.dumps(metrics, indent=2))

    # Refit on all data for the deployed model (hyperparameters already chosen).
    model.fit(X, y)

    OUT.parent.mkdir(exist_ok=True)
    joblib.dump(
        {
            "pipeline": model,
            "features": FEATURES,
            "train_X": X.reset_index(drop=True),
            "train_y": y.reset_index(drop=True),
            "crop_medians": df.groupby(TARGET)[FEATURES].median(),
            "metrics": metrics,
        },
        OUT,
    )
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
