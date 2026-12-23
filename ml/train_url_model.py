"""
Retrain the URL phishing model.

Run from the repo root:

    python ml/train_url_model.py

Reads ml/data/PhiUSIIL_Phishing_URL_Dataset.csv, validates on a domain-aware
split, prints metrics plus a smoke test, and writes
ml/models/phishing_url_tfidf_model.joblib.

Model: character TF-IDF over the normalised URL plus 22 numeric URL features,
combined with a logistic regression classifier.

What was wrong before, and what this script does about it
--------------------------------------------------------
The old model reported 99.6% accuracy and then called google.com phishing. It
had learned the *format* of the PhiUSIIL rows instead of anything about
phishing:

1. Every legitimate row in PhiUSIIL is stored as "https://www.<domain>" with no
   path; phishing rows mostly have no "www." and often a path. So "starts with
   https://www." and "has no path" alone separated the classes. Fixes here:
   the URL is normalised (scheme and leading "www." dropped) and the legitimate
   class is augmented with realistic paths and subdomains, so a path stops
   meaning "phishing".

2. Raw URL length was the next shortcut. Lengths are now log-scaled so a long
   URL is not automatically suspicious.

3. Brand names appear in PhiUSIIL only inside phishing URLs, so character
   n-grams of "google"/"amazon" learned a phishing weight and every real brand
   domain was flagged. Brand tokens are masked before vectorising.

4. Some phishing rows are pages hosted on a free subdomain provider
   (github.io, ipfs.io, docs.google.com forms...). The URL alone cannot show
   that, and keeping them teaches the model that "github" means phishing, so
   they are dropped.

The smoke test at the end fails the build if any of those obvious URLs
regresses, so the model cannot be saved in the broken state again.
"""

import random
import sys
from pathlib import Path

import joblib
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GroupShuffleSplit

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.features import (  # noqa: E402
    FEATURE_NAMES,
    feature_vector,
    split_url,
    vectorizer_text,
)

DATA_PATH = REPO_ROOT / "ml" / "data" / "PhiUSIIL_Phishing_URL_Dataset.csv"
MODEL_PATH = REPO_ROOT / "ml" / "models" / "phishing_url_tfidf_model.joblib"

LABEL_MAPPING = {0: "Phishing", 1: "Legitimate"}

# Free subdomain / hosting providers. Phishing pages hosted here are
# indistinguishable from the URL alone, and keeping them poisons brand tokens.
FREE_HOSTS = (
    "github.io", "blogspot.com", "blogspot.in", "ipfs.io", "cloudflare-ipfs.com",
    "fleek.co", "pages.dev", "netlify.app", "web.app", "firebaseapp.com",
    "weebly.com", "wixsite.com", "godaddysites.com", "000webhostapp.com",
    "sharepoint.com", "docs.google.com", "forms.gle", "storage.googleapis.com",
    "amazonaws.com", "s3.amazonaws.com", "glitch.me", "repl.co", "vercel.app",
    "herokuapp.com", "wordpress.com", "tumblr.com", "githubusercontent.com",
)

# Realistic paths used to augment the legitimate class.
AUGMENT_PATHS = (
    "/dp/B08N5WRWNW", "/watch?v=dQw4w9WgXcQ", "/document/d/1a2b3c4d5e6f/edit",
    "/questions/12345678/how-to-fix", "/p/98765432", "/user/profile/12345",
    "/en/docs/reference/api-v2.html", "/posts/2024/05/12/some-post-slug",
    "/products/electronics/phones/samsung-galaxy-s24",
    "/shop?category=shoes&page=2&sort=price", "/news/2024/05/announcement",
    "/about", "/contact", "/login", "/account/settings", "/help/faq",
    "/search?q=shoes", "/wp-content/uploads/2024/01/image.jpg",
    "/blog/2024/05/hello-world",
)
AUGMENT_SUBDOMAINS = (
    "mail", "docs", "support", "accounts", "help", "news", "shop", "blog",
    "api", "careers",
)

# A URL any person would call safe, plus obvious phishing patterns. The script
# refuses to save the model if any of these regress.
SMOKE_TEST = [
    ("https://google.com", "Legitimate"),
    ("https://github.com/naichal18", "Legitimate"),
    ("https://wikipedia.org", "Legitimate"),
    ("https://example.com", "Legitimate"),
    ("http://paypal-secure-login-verify.xyz/account", "Phishing"),
    ("http://192.168.1.1/login", "Phishing"),
    ("https://free-gift-card-claim.top", "Phishing"),
]


def registrable_domain(host):
    parts = host.split(".")
    return host if len(parts) <= 2 else ".".join(parts[-2:])


def is_free_host(url):
    host = split_url(url)[1]
    return any(host == h or host.endswith("." + h) for h in FREE_HOSTS)


def augment_legit_url(url, rng):
    """Same site, with a plausible path and sometimes a subdomain."""
    host = split_url(url)[1]
    if rng.random() < 0.25:
        host = rng.choice(AUGMENT_SUBDOMAINS) + "." + host
    return f"https://{host}{rng.choice(AUGMENT_PATHS)}"


def build_matrix(urls, vectorizer, fitted=False):
    """Numeric features + character TF-IDF, ready for the classifier."""
    dense = [feature_vector(u) for u in urls]
    text = [vectorizer_text(u) for u in urls]
    tfidf = vectorizer.fit_transform(text) if fitted else vectorizer.transform(text)
    return hstack([csr_matrix(dense), tfidf]).tocsr()


def main():
    df = pd.read_csv(DATA_PATH)[["URL", "label"]].dropna()
    df["group"] = df["URL"].map(lambda u: registrable_domain(split_url(u)[1]))
    print(f"Dataset: {len(df)} URLs ({df['label'].value_counts().to_dict()})")

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(splitter.split(df, df["label"], groups=df["group"]))
    train, test = df.iloc[train_idx].copy(), df.iloc[test_idx]
    print(f"Train: {len(train)}  Test: {len(test)}  (split by registrable domain)")

    noisy = train["URL"].map(is_free_host) & (train["label"] == 0)
    train = train[~noisy]
    print(f"Dropped {int(noisy.sum())} free-host phishing rows")

    rng = random.Random(42)
    legit = train[train["label"] == 1]
    augmented = pd.DataFrame({
        "URL": [augment_legit_url(u, rng) for u in legit["URL"]],
        "label": 1,
    })
    train = pd.concat([train[["URL", "label"]], augmented], ignore_index=True)
    print(f"Augmented legitimate class -> {len(train)} training rows")

    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 4),
        min_df=3,
        max_features=30000,
        lowercase=True,
    )
    X_train = build_matrix(train["URL"].tolist(), vectorizer, fitted=True)
    X_test = build_matrix(test["URL"].tolist(), vectorizer)

    classifier = LogisticRegression(
        C=1.0, max_iter=1000, solver="liblinear", random_state=42
    )
    classifier.fit(X_train, train["label"])

    predicted = classifier.predict(X_test)
    metrics = {
        "split_type": "Domain-aware GroupShuffleSplit (20% held out)",
        "accuracy": float(accuracy_score(test["label"], predicted)),
        "precision": float(precision_score(test["label"], predicted)),
        "recall": float(recall_score(test["label"], predicted)),
        "f1": float(f1_score(test["label"], predicted)),
        "test_size": int(len(test)),
        "train_size_after_augmentation": int(len(train)),
    }
    print("\nHeld-out metrics")
    print(f"  accuracy  {metrics['accuracy']:.4f}")
    print(f"  precision {metrics['precision']:.4f}")
    print(f"  recall    {metrics['recall']:.4f}")
    print(f"  f1        {metrics['f1']:.4f}")
    print("\nConfusion matrix (rows = truth, cols = prediction)")
    print(confusion_matrix(test["label"], predicted))
    print("\n" + classification_report(
        test["label"], predicted, target_names=["Phishing", "Legitimate"]
    ))

    smoke_urls = [u for u, _ in SMOKE_TEST]
    smoke_pred = classifier.predict(build_matrix(smoke_urls, vectorizer))
    print("Smoke test")
    failures = 0
    for (url, expected), got in zip(SMOKE_TEST, smoke_pred):
        label = LABEL_MAPPING[int(got)]
        ok = label == expected
        failures += not ok
        print(f"  [{'ok  ' if ok else 'FAIL'}] {url:48s} -> {label}")
    if failures:
        raise SystemExit(f"{failures} smoke-test URLs failed - model not saved")

    artifact = {
        "vectorizer": vectorizer,
        "model": classifier,
        "feature_names": FEATURE_NAMES,
        "label_mapping": LABEL_MAPPING,
        "model_type": "Character TF-IDF + URL features + Logistic Regression",
        "validation": metrics,
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, MODEL_PATH)
    print(f"\nSaved {MODEL_PATH} ({MODEL_PATH.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
