# Next-Crop Advisor

A Streamlit app that suggests the top 3 crops to plant next on a plot, based on soil and weather readings and the previous crop. It uses a K-Nearest Neighbors model, plus a rule-based rotation layer that only nudges scores up or down (a soft penalty).

## Files

| File | Purpose |
|---|---|
| `data/Crop_recommendation.csv` | Kaggle Crop Recommendation Dataset (2,200 rows, 22 crops) |
| `train_model.py` | Validates data, tunes KNN with stratified 5-fold CV, evaluates on a 20% test split, saves the model |
| `recommender.py` | Match score, rotation rule table and soft-penalty re-ranking, one-line reasons |
| `compare_models.py` | Trains Random Forest, Logistic Regression, Decision Tree and Naive Bayes on the same splits as KNN; writes `results/cv_folds.csv` and `results/test_results.csv` |
| `rotation_comparison.py` | Runs every model through the soft penalty; writes `results/rotation_rows.csv` and `results/rotation_summary.csv` |
| `stress_test.py` | Pushes one input at a time to 0, the dataset min/max, and 1.25–3× the max; writes `results/stress_rows.csv` and `results/stress_summary.csv` |
| `app.py` | Streamlit interface |
| `model/knn_pipeline.joblib` | Saved pipeline (scaler + KNN), already trained |

## Run locally

```bash
pip install -r requirements.txt
python train_model.py      # optional: the model is already included
streamlit run app.py
```

## Deploy (Streamlit Community Cloud)

Push this folder to a GitHub repository, then on share.streamlit.io choose **New app**, pick the repo, and set the main file to `app.py`. Commit the `model/` folder so the app does not need to retrain.

## How it works

- **Model:** StandardScaler + KNN in one scikit-learn pipeline. Grid search over k (5–21), uniform or distance weighting, and Euclidean or Manhattan distance. Best: k = 5, distance weighting, Manhattan.
- **Results (held-out test, 440 rows):** accuracy 98.2%, macro F1 98.2%, top-3 accuracy 100%. These are high because the dataset is clean and idealized.
- **Match score:** KNN vote share is almost always 100% for one crop and 0% for the rest, so the app blends it 50/50 with each crop's similarity (mean distance to that crop's 5 nearest records, through a softmax). This gives the 2nd and 3rd suggestions real scores without changing the top pick's accuracy.
- **Rotation (soft penalty):** previous crop ×0.5, same botanical family ×0.8, legume after a non-legume ×1.15, heavy feeder after a legume ×1.10, then re-normalized. The previous crop can still appear in the top 3 if it matches the readings strongly. These rules come from agronomy sources, not from the data, because the dataset has no crop history.
