"""Next-Crop Advisor: Streamlit app.  Run:  streamlit run app.py"""
import math
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from recommender import ANNUAL_CROPS, CROP_RULES, apply_rotation, knn_scores, reason

MODEL_PATH = Path(__file__).parent / "model" / "knn_pipeline.joblib"

st.set_page_config(page_title="Next-Crop Advisor", page_icon="🌱", layout="wide")


@st.cache_resource
def load_bundle():
    return joblib.load(MODEL_PATH)


if not MODEL_PATH.exists():
    st.error("Model not found. Run `python train_model.py` first.")
    st.stop()

bundle = load_bundle()
FEATURES = bundle["features"]
train_X = bundle["train_X"]
medians = bundle["crop_medians"]
stds = train_X.std()

# Slider settings: label, step, default (defaults = a typical maize field)
SLIDERS = {
    "N": ("Nitrogen, N (kg/ha)", 1.0),
    "P": ("Phosphorus, P (kg/ha)", 1.0),
    "K": ("Potassium, K (kg/ha)", 1.0),
    "temperature": ("Temperature (°C)", 0.1),
    "humidity": ("Humidity (%)", 0.1),
    "ph": ("Soil pH", 0.1),
    "rainfall": ("Rainfall (mm)", 1.0),
}

def _sync(src: str, dst: str) -> None:
    """Copy the value from the widget the user changed to its partner."""
    st.session_state[dst] = st.session_state[src]


# ---------------- Sidebar: inputs ----------------
with st.sidebar:
    st.header("Field readings")
    inputs = {}
    for f, (label, step) in SLIDERS.items():
        # Range = dataset min/max, rounded outward to the slider step only.
        d = 1 if step == 1 else 10
        lo = math.floor(train_X[f].min() * d) / d
        hi = math.ceil(train_X[f].max() * d) / d
        default = round(min(max(medians.loc["maize", f], lo), hi), 0 if d == 1 else 1)
        # A slider and a text field share one value: changing either updates the other.
        sk, nk = f"{f}_slider", f"{f}_text"
        if sk not in st.session_state:
            st.session_state[sk] = st.session_state[nk] = float(default)
        st.slider(label, float(lo), float(hi), step=step, key=sk,
                  on_change=_sync, args=(sk, nk),
                  help=f"Dataset range: {train_X[f].min():g} to {train_X[f].max():g}")
        st.number_input(f"{label}, typed value", float(lo), float(hi), step=step,
                        key=nk, on_change=_sync, args=(nk, sk),
                        format="%.0f" if step == 1 else "%.1f",
                        label_visibility="collapsed")
        inputs[f] = st.session_state[sk]
    st.divider()
    previous = st.selectbox(
        "Previous crop on this plot", ["(none / new plot)"] + ANNUAL_CROPS,
        help="Seasonal (annual) crops only. Orchards and plantation crops are "
             "not rotated each season, so they are not listed here.")
    previous = None if previous.startswith("(") else previous
    go = st.button("Get recommendation", type="primary", width="stretch")

# ---------------- Main panel ----------------
st.title("🌱 Next-Crop Advisor")
st.caption("Soil-based crop recommendation with rotation guidance for small-scale farmers")

if not go:
    st.info("Set the soil and weather readings in the sidebar, choose the previous "
            "crop, then press **Get recommendation**.")
    st.stop()

X = pd.DataFrame([inputs])[FEATURES]
classes = bundle["pipeline"].classes_
base = pd.Series(knn_scores(bundle, X)[0], index=classes)
final, notes = apply_rotation(base, previous)

base_top3 = base.sort_values(ascending=False).index[:3].tolist()
top3 = final.sort_values(ascending=False).head(3)

st.subheader("Top 3 suggested crops")
cols = st.columns(3)
for i, (col, (crop, score)) in enumerate(zip(cols, top3.items()), start=1):
    r = CROP_RULES.loc[crop]
    tags = [r.family]
    if r.legume:
        tags.append("legume")
    if r.perennial:
        tags.append("long-term planting (years)")
    with col:
        with st.container(border=True):
            st.markdown(f"### {i}. {crop.title()}")
            st.metric("Match score", f"{score:.0%}")
            st.progress(float(score))
            st.write(reason(inputs, crop, medians, stds))
            st.caption(" · ".join(tags))
            for n in notes.get(crop, []):
                st.caption(f"↻ {n}")

# Rotation note
if previous:
    msgs = []
    if previous in top3.index:
        msgs.append(f"**{previous.title()}** was ranked lower because it was the previous "
                    "crop. It still appears because its soil and weather match is strong.")
    elif previous in base_top3:
        msgs.append(f"**{previous.title()}** was ranked lower because it was the previous "
                    "crop, so other crops now rank above it.")
    for c in top3.index:
        if c != previous and any(n.startswith("ranked lower") for n in notes.get(c, [])):
            msgs.append(f"**{c.title()}** was ranked lower ({notes[c][0].replace('ranked lower: ', '')}) "
                        "but still fits these readings well.")
    for c in base_top3:
        if c != previous and c not in top3.index and c in notes:
            msgs.append(f"**{c.title()}** dropped out of the top 3 "
                        f"({notes[c][0].replace('ranked lower: ', '')}).")
    moved_up = [c for c in top3.index if c not in base_top3]
    if moved_up:
        msgs.append("Now in the top 3 after re-ranking: "
                    + ", ".join(c.title() for c in moved_up) + ".")
    if msgs:
        st.warning("**Rotation note.** " + " ".join(msgs))
    else:
        st.success(f"Rotation check: none of the top 3 repeats {previous} or its "
                   "family, so the ranking was not changed.")

st.caption("⚠️ Advisory only. Suggestions come from a public dataset and general rotation "
           "rules. Confirm with a soil test and your local agricultural technician "
           "before planting.")

# ---------------- Explanations ----------------
with st.expander("Most similar records in the dataset"):
    pipe = bundle["pipeline"]
    Z = pipe.named_steps["scaler"].transform(X)
    dist, idx = pipe.named_steps["knn"].kneighbors(Z, n_neighbors=5)
    sim = train_X.iloc[idx[0]].copy()
    sim.insert(0, "crop", bundle["train_y"].iloc[idx[0]].values)
    sim["distance"] = dist[0].round(2)
    st.dataframe(sim.reset_index(drop=True), width="stretch")

with st.expander("All crop scores (before and after rotation)"):
    table = pd.DataFrame({"KNN match score": base, "After rotation": final})
    table = table.sort_values("After rotation", ascending=False)
    st.dataframe(table.style.format("{:.1%}"), width="stretch")

with st.expander("About the model"):
    m = bundle["metrics"]
    p = m["best_params"]
    st.markdown(
        f"- **Model:** K-Nearest Neighbors (k = {p['n_neighbors']}, "
        f"{p['weights']} weighting, {p['metric']} distance), with standardized inputs.\n"
        f"- **Held-out test:** accuracy {m['test_accuracy']:.1%}, macro F1 "
        f"{m['test_macro_f1']:.1%}; the app's match score reaches top-3 accuracy "
        f"{m['app_score_top3_accuracy']:.1%} ({m['n_test']} test rows).\n"
        "- **Match score:** half KNN vote share, half similarity to each crop's 5 "
        "nearest records, so the 2nd and 3rd suggestions are meaningful.\n"
        "- **Rotation:** rule-based soft adjustments (not learned from data): "
        "previous crop ×0.5, same family ×0.8, legume after non-legume ×1.15, "
        "heavy feeder after legume ×1.10, then re-normalized. Applies only when "
        "the previous crop is an annual crop; orchards and plantations are not "
        "rotated season to season.\n"
        "- Scores are high because the dataset is clean and idealized; real fields "
        "will be noisier."
    )
    st.dataframe(CROP_RULES, width="stretch")

RESULTS = Path(__file__).parent / "results"
with st.expander("Model comparison (same splits)"):
    if (RESULTS / "test_results.csv").exists():
        folds = pd.read_csv(RESULTS / "cv_folds.csv")
        test = pd.read_csv(RESULTS / "test_results.csv").set_index("model")
        cv = folds.groupby("model")["macro_f1"].agg(["mean", "std"])
        comp = pd.DataFrame({
            "CV macro F1 (mean)": cv["mean"], "CV macro F1 (std)": cv["std"],
            "Test macro F1": test["macro_f1"], "Test top-3 accuracy": test["top3_accuracy"],
        }).sort_values("CV macro F1 (mean)", ascending=False)
        st.dataframe(comp.style.format("{:.3f}"), width="stretch")
        st.caption("All models meet the 95% macro F1 target. KNN is used in the app "
                   "because each suggestion can be explained by showing the most "
                   "similar records in the dataset.")
    else:
        st.info("Run `python compare_models.py` to generate the comparison.")
