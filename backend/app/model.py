from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack

from .features import feature_vector, vectorizer_text
from .typosquat import check_url as check_typosquat


# ============================================================
# Project Paths
# ============================================================

# Project root:
# phishing-website-detection/
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Final saved ML model
MODEL_PATH = (
    PROJECT_ROOT
    / "ml"
    / "models"
    / "phishing_url_tfidf_model.joblib"
)


# ============================================================
# Load Final Model
# ============================================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model file not found: {MODEL_PATH}"
    )

model_artifact = joblib.load(MODEL_PATH)

if "feature_names" not in model_artifact:
    raise RuntimeError(
        "The saved model is from the old pipeline (raw-URL TF-IDF only) and "
        "would classify every URL as phishing. Regenerate it with "
        "`python ml/train_url_model.py` and redeploy."
    )


# ============================================================
# Extract Saved Model Components
# ============================================================

vectorizer = model_artifact["vectorizer"]

model = model_artifact["model"]

FEATURE_NAMES = model_artifact["feature_names"]

LABEL_MAPPING = model_artifact["label_mapping"]


# ============================================================
# Prediction Function
# ============================================================

def predict_url(url: str) -> dict:
    """
    Build the same feature matrix the model was trained on (numeric URL
    features + character TF-IDF) and return the phishing prediction.
    """

    # --------------------------------------------------------
    # 1. Numeric URL features + normalised text
    #    (normalisation lives in features.py so training and
    #    inference can never drift apart)
    # --------------------------------------------------------

    dense = csr_matrix([feature_vector(url)])

    text_features = vectorizer.transform([vectorizer_text(url)])

    # --------------------------------------------------------
    # 2. Combine into the trained layout
    # --------------------------------------------------------

    url_features = hstack([dense, text_features]).tocsr()

    # --------------------------------------------------------
    # 3. Make prediction
    # --------------------------------------------------------

    prediction = int(model.predict(url_features)[0])

    # --------------------------------------------------------
    # 4. Get prediction probabilities
    # --------------------------------------------------------

    probabilities = model.predict_proba(url_features)[0]

    label = LABEL_MAPPING[prediction]

    probability = float(
        probabilities[prediction]
    )

    # --------------------------------------------------------
    # 5. Typosquat guard
    #
    # The model only sees character patterns, so a one-letter
    # lookalike such as ceogle.com reads as an ordinary word.
    # The guard knows the popular domains and can override the
    # model in both directions: flag a lookalike, or vouch for a
    # domain that really is the brand it looks like.
    # --------------------------------------------------------

    typosquat = check_typosquat(url)

    if typosquat["flagged"] and label != "Phishing":
        prediction = 0
        label = "Phishing"
        probability = typosquat["confidence"]

    elif typosquat["flagged"]:
        probability = max(probability, typosquat["confidence"])

    elif typosquat["allowlisted"] and label == "Phishing":
        prediction = 1
        label = "Legitimate"
        probability = max(float(probabilities[1]), typosquat["confidence"])

    # --------------------------------------------------------
    # 6. Return structured result
    # --------------------------------------------------------

    return {
        "prediction": int(prediction),
        "label": label,
        "probability": probability,
        "typosquat": typosquat,
        "features": {
            "model_type": model_artifact.get(
                "model_type",
                "Character TF-IDF + URL features + Logistic Regression"
            )
        }
    }
