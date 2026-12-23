"""
URL normalisation and feature extraction.

This module is the single source of truth for how a raw URL is turned into
model input. Both the training script (ml/train_url_model.py) and the API
(backend/app/model.py) import it, so training and inference can never drift.

Why normalise first: the PhiUSIIL dataset stores every legitimate URL as a bare
homepage ("https://www.example.com") and many phishing URLs without "www.".
A model trained on the raw strings learns the *format* of the URL instead of
its content, and then calls google.com phishing. Stripping the scheme and the
leading "www." removes that shortcut.
"""

import math
import re
from urllib.parse import urlparse

SCHEME_RE = re.compile(r"^\s*[a-zA-Z][a-zA-Z0-9+.\-]*://")
WWW_RE = re.compile(r"^www\d*\.", re.IGNORECASE)
IPV4_RE = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")

# TLDs that are free/cheap and heavily abused by phishing campaigns.
SUSPICIOUS_TLDS = {
    "tk", "ml", "ga", "cf", "gq", "xyz", "top", "click", "link", "work", "zip",
    "mov", "icu", "buzz", "monster", "sbs", "cam", "rest", "pw", "cc", "su", "ws",
    "online", "site", "website", "space", "fun", "store", "live", "shop", "info",
    "support", "email", "country", "stream", "download", "racing", "review",
    "party", "trade", "science", "date", "faith", "loan", "men", "gdn", "bid",
    "win", "vip", "best", "life", "world", "today", "host", "press", "fit",
}

# Words that phishing pages put in the host or path to look urgent/official.
SUSPICIOUS_WORDS = (
    "login", "signin", "logon", "verify", "verification", "secure", "account",
    "update", "confirm", "password", "wallet", "recovery", "billing", "free",
    "gift", "claim", "bonus", "prize", "unlock", "alert", "suspended",
    "validate", "authenticate", "authorize", "refund",
)

# Famous brands. In PhiUSIIL every occurrence of a brand name sits inside a
# phishing URL (docs.google.com forms, amazon-verify.tk, ...), so character
# n-grams of brand names learn a strong "phishing" weight and then flag the real
# brand domains. The brand token is masked in the text the vectorizer sees; the
# structure around it (hyphens, TLD, keywords, subdomains) still carries signal.
BRANDS = (
    "google", "gmail", "github", "amazon", "apple", "microsoft", "paypal",
    "netflix", "facebook", "instagram", "whatsapp", "linkedin", "twitter",
    "youtube", "dropbox", "adobe", "icloud", "outlook", "office365", "sbi",
    "hdfc", "icici", "axis", "paytm", "flipkart", "irctc", "steam",
    "steamcommunity", "binance", "coinbase", "chase", "wellsfargo",
    "bankofamerica", "dhl", "fedex", "usps", "spotify", "discord", "telegram",
    "zomato", "swiggy", "chatgpt", "openai",
)
BRAND_RE = re.compile("|".join(BRANDS), re.IGNORECASE)

# Length features are used on a log scale: raw length is strongly bimodal in
# the dataset (legitimate rows are short homepages), and a linear model
# extrapolates that into "any long URL is phishing".
LOG_SCALED = {"host_len", "url_len", "query_len"}

FEATURE_NAMES = [
    "host_len",
    "host_digits",
    "host_digit_ratio",
    "host_hyphens",
    "host_dots",
    "subdomains",
    "is_ip",
    "is_https",
    "has_port",
    "has_at",
    "host_entropy",
    "longest_label",
    "suspicious_tld",
    "tld_len",
    "suspicious_words_in_host",
    "url_len",
    "suspicious_words_in_path",
    "query_len",
    "num_params",
    "special_char_ratio",
    "upper_char_ratio",
    "host_underscore",
]


def split_url(url):
    """Return (parsed, normalised_host, path, query) for a raw URL string."""
    raw = str(url).strip()
    if not SCHEME_RE.match(raw):
        # Assume https when the user types a bare domain ("google.com"):
        # the model treats a plain-http URL as a mild phishing signal, and
        # punishing someone for not typing the scheme is wrong.
        raw = "https://" + raw
    parsed = urlparse(raw)
    host = parsed.netloc.split("@")[-1].split(":")[0].lower().strip(".")
    host = WWW_RE.sub("", host)
    return parsed, host, parsed.path or "", parsed.query or ""


def normalize_url(url):
    """Normalised text the char TF-IDF vectorizer is fitted on."""
    _, host, path, query = split_url(url)
    text = host + path
    if query:
        text += "?" + query
    return text.rstrip("/")


def vectorizer_text(url):
    """Text actually fed to the vectorizer: normalised, brands masked."""
    return BRAND_RE.sub("brand", normalize_url(url))


def _entropy(text):
    if not text:
        return 0.0
    counts = {}
    for ch in text:
        counts[ch] = counts.get(ch, 0) + 1
    n = len(text)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def extract_url_features(url):
    """Return an ordered dict of numeric features for one URL."""
    parsed, host, path, query = split_url(url)
    raw = str(url).strip()
    labels = host.split(".") if host else [""]
    tld = labels[-1]
    digits = sum(ch.isdigit() for ch in host)
    host_len = len(host)

    return {
        "host_len": host_len,
        "host_digits": digits,
        "host_digit_ratio": digits / max(host_len, 1),
        "host_hyphens": host.count("-"),
        "host_dots": host.count("."),
        "subdomains": max(len(labels) - 2, 0),
        "is_ip": int(bool(IPV4_RE.match(host))),
        "is_https": int(parsed.scheme.lower() == "https"),
        "has_port": int(":" in parsed.netloc.split("@")[-1]),
        "has_at": int("@" in parsed.netloc),
        "host_entropy": _entropy(host),
        "longest_label": max((len(x) for x in labels), default=0),
        "suspicious_tld": int(tld in SUSPICIOUS_TLDS),
        "tld_len": len(tld),
        "suspicious_words_in_host": sum(host.count(w) for w in SUSPICIOUS_WORDS),
        "url_len": len(raw),
        "suspicious_words_in_path": sum(
            (host + path + query).lower().count(w) for w in SUSPICIOUS_WORDS
        ),
        "query_len": len(query),
        "num_params": query.count("&") + 1 if query else 0,
        "special_char_ratio": sum(not ch.isalnum() for ch in raw) / max(len(raw), 1),
        "upper_char_ratio": sum(ch.isupper() for ch in raw) / max(len(raw), 1),
        "host_underscore": host.count("_"),
    }


def feature_vector(url):
    """Features as a plain list in FEATURE_NAMES order, ready for the model."""
    row = extract_url_features(url)
    return [
        math.log1p(row[name]) if name in LOG_SCALED else row[name]
        for name in FEATURE_NAMES
    ]
