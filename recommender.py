"""Scoring, explanation and rotation logic shared by train_model.py and app.py."""
import numpy as np
import pandas as pd

TEMPERATURE = 1.0   # softness of the per-crop similarity score
NEIGHBORS_PER_CROP = 5
BLEND = 0.5         # weight of KNN vote share vs per-crop similarity

UNITS = {"N": "kg/ha", "P": "kg/ha", "K": "kg/ha", "temperature": "°C",
         "humidity": "%", "ph": "", "rainfall": "mm"}
LABELS = {"N": "nitrogen", "P": "phosphorus", "K": "potassium",
          "temperature": "temperature", "humidity": "humidity", "ph": "pH",
          "rainfall": "rainfall"}

# ---------------------------------------------------------------------------
# Rotation rule table (rule-based layer; NOT learned from data).
# family: botanical family | feeder: heavy / light nutrient demand
# legume: fixes nitrogen | perennial: orchard/plantation crop
# Sources: legumes and diversified rotations (Liu et al., 2022 [2]);
# avoiding same crop/family to limit pests and disease (Zou et al., 2024 [1]).
# ---------------------------------------------------------------------------
CROP_RULES = pd.DataFrame(
    [
        # crop,        family,          feeder,  legume, perennial
        ("rice",        "Poaceae",       "heavy", False, False),
        ("maize",       "Poaceae",       "heavy", False, False),
        ("chickpea",    "Fabaceae",      "light", True,  False),
        ("kidneybeans", "Fabaceae",      "light", True,  False),
        ("pigeonpeas",  "Fabaceae",      "light", True,  False),
        ("mothbeans",   "Fabaceae",      "light", True,  False),
        ("mungbean",    "Fabaceae",      "light", True,  False),
        ("blackgram",   "Fabaceae",      "light", True,  False),
        ("lentil",      "Fabaceae",      "light", True,  False),
        ("watermelon",  "Cucurbitaceae", "heavy", False, False),
        ("muskmelon",   "Cucurbitaceae", "heavy", False, False),
        ("cotton",      "Malvaceae",     "heavy", False, False),
        ("jute",        "Malvaceae",     "heavy", False, False),
        ("banana",      "Musaceae",      "heavy", False, True),
        ("papaya",      "Caricaceae",    "heavy", False, True),
        ("pomegranate", "Lythraceae",    "light", False, True),
        ("mango",       "Anacardiaceae", "light", False, True),
        ("grapes",      "Vitaceae",      "light", False, True),
        ("apple",       "Rosaceae",      "light", False, True),
        ("orange",      "Rutaceae",      "light", False, True),
        ("coconut",     "Arecaceae",     "light", False, True),
        ("coffee",      "Rubiaceae",     "light", False, True),
    ],
    columns=["crop", "family", "feeder", "legume", "perennial"],
).set_index("crop")

# Soft multipliers: small nudges, followed by re-normalisation.
SAME_CROP = 0.50          # previous crop is penalised, never removed
SAME_FAMILY = 0.80
LEGUME_AFTER_NONLEGUME = 1.15
HEAVY_AFTER_LEGUME = 1.10


def knn_scores(bundle, X: pd.DataFrame) -> np.ndarray:
    """Match score per crop (rows = inputs, columns = pipeline.classes_).

    KNN vote share alone is almost always 100% for one crop and 0% for the
    rest on this dataset, so it is blended with a per-crop similarity:
    the mean distance to that crop's 5 nearest training records, turned
    into a score with a softmax. Both parts use the same scaled space.
    """
    pipe = bundle["pipeline"]
    scaler, knn = pipe[0], pipe[-1]
    Z = scaler.transform(X[bundle["features"]])
    Z_train = scaler.transform(bundle["train_X"])
    y_train = bundle["train_y"].to_numpy()
    p = 1 if knn.metric == "manhattan" else 2

    D = np.zeros((len(Z), len(pipe.classes_)))
    for j, crop in enumerate(pipe.classes_):
        Zc = Z_train[y_train == crop]
        dist = (np.abs(Z[:, None, :] - Zc[None, :, :]) ** p).sum(axis=2) ** (1 / p)
        D[:, j] = np.sort(dist, axis=1)[:, :NEIGHBORS_PER_CROP].mean(axis=1)
    sim = np.exp(-(D - D.min(axis=1, keepdims=True)) / TEMPERATURE)
    sim /= sim.sum(axis=1, keepdims=True)

    vote = pipe.predict_proba(X[bundle["features"]])
    return BLEND * vote + (1 - BLEND) * sim


# Rotation covers annual-to-annual switches only. A perennial (orchard,
# plantation) is not rotated each season: replacing it means clearing it.
ANNUAL_CROPS = sorted(CROP_RULES.index[~CROP_RULES.perennial])


def apply_rotation(scores: pd.Series, previous: str | None):
    """Apply soft rotation multipliers and re-normalise.

    Only an annual previous crop triggers the rules; anything else
    returns the scores unchanged.
    Returns (adjusted scores, {crop: [rule descriptions]}).
    """
    if not previous or previous not in ANNUAL_CROPS:
        return scores, {}
    prev = CROP_RULES.loc[previous]
    adjusted, notes = scores.copy(), {}
    for crop in adjusted.index:
        rule = CROP_RULES.loc[crop]
        factor, why = 1.0, []
        if crop == previous:
            factor *= SAME_CROP
            why.append("ranked lower because it was the previous crop")
        elif rule.family == prev.family:
            factor *= SAME_FAMILY
            why.append(f"ranked lower: same family as {previous}, {rule.family}")
        if rule.legume and not prev.legume:
            factor *= LEGUME_AFTER_NONLEGUME
            why.append(f"legume: helps restore soil nitrogen after {previous}")
        if prev.legume and rule.feeder == "heavy" and not rule.legume:
            factor *= HEAVY_AFTER_LEGUME
            why.append(f"heavy feeder: can use nitrogen left by {previous}")
        if factor != 1.0:
            adjusted[crop] *= factor
            notes[crop] = why
    return adjusted / adjusted.sum(), notes


def reason(inputs: dict, crop: str, medians: pd.DataFrame, stds: pd.Series) -> str:
    """One-line reason: the two inputs closest to the crop's typical values."""
    gap = ((pd.Series(inputs) - medians.loc[crop]).abs() / stds).sort_values()
    parts = []
    for f in gap.index[:2]:
        u = UNITS[f]
        parts.append(f"{LABELS[f]} {inputs[f]:g}{(' ' + u) if u else ''} "
                     f"(typical {medians.loc[crop, f]:.3g})")
    return f"Close to typical {crop} conditions: " + " and ".join(parts) + "."
