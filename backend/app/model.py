from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack

from .features import feature_vector, vectorizer_text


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

    prediction = model.predict(url_features)[0]

    # --------------------------------------------------------
    # 4. Get prediction probabilities
    # --------------------------------------------------------

    probabilities = model.predict_proba(url_features)[0]

    probability = float(
        probabilities[int(prediction)]
    )

    # --------------------------------------------------------
    # 5. Return structured result
    # --------------------------------------------------------

    return {
        "prediction": int(prediction),
        "label": LABEL_MAPPING[int(prediction)],
        "probability": probability,
        "features": {
            "model_type": model_artifact.get(
                "model_type",
                "Character TF-IDF + URL features + Logistic Regression"
            )
        }
    }
