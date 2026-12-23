"""
Typosquat guard.

The URL model looks at character n-grams and URL shape, so it has no idea that
"ceogle.com" is one keystroke away from a household name. This module adds that
knowledge as a separate check that runs on top of the model:

  * the registrable domain (eTLD+1) is compared, never the path, query or
    subdomain, so github.com/naichal18 and accounts.google.com are judged on
    "github.com" and "google.com";
  * homoglyphs and digit substitutions are folded first (paypa1 -> paypal,
    micros0ft -> microsoft, rn -> m), so those lookalikes land exactly on the
    real brand;
  * a domain that is not in the popular list but is within 1-2 edits of one is
    reported as a lookalike. Short popular domains are exempt (x.com has too
    many one-edit neighbours to be meaningful), and a 2-edit match also has to
    share the same public suffix, which keeps github.io away from github.com.

The popular-domain list is bundled in popular_domains.txt: the Tranco top
10,000 registrable domains, list WNLP9 (daily list created 2026-12-22, which
combines Crux, Farsight, Majestic, Radar and Umbrella). 10,000 lines, 126 KB.
Nothing is fetched at runtime.

Everything here is pure Python and offline; if the list file is missing the
guard simply reports "not checked" instead of breaking the API.
"""

import functools
from pathlib import Path

try:  # imported as part of the app package
    from .features import split_url
except ImportError:  # imported as a plain script (tests)
    from features import split_url

DATA_FILE = Path(__file__).with_name("popular_domains.txt")

# Confidence the guard reports when it overrides the model. It is the guard's
# own confidence, not the model's, and the response says so in
# typosquat.source.
CONFIDENCE_HOMOGLYPH = 0.95
CONFIDENCE_DISTANCE_1 = 0.90
CONFIDENCE_DISTANCE_2 = 0.85
CONFIDENCE_ALLOWLIST = 0.90

MAX_DISTANCE = 2
MIN_LENGTH_FOR_DISTANCE_1 = 7     # x.com (5) and t.co (4) are left alone
MIN_LENGTH_FOR_DISTANCE_2 = 10    # two edits only count on long names

# Only famous domains are worth protecting: comparing against all 10,000 entries
# flagged real businesses that merely resemble a mid-tier site (kotak.com vs
# kotaku.com, render.com vs bynder.com, unacademy.com vs academy.com). The list
# file is in Tranco rank order, so the line number is the rank.
MAX_RANK_FOR_DISTANCE_1 = 3000
MAX_RANK_FOR_DISTANCE_2 = 1500

# Second-level labels that behave like a TLD (enough for the domains a URL
# checker sees in practice; a miss only means we compare the last two labels).
MULTI_PART_SUFFIXES = frozenset({
    "co.uk", "org.uk", "ac.uk", "gov.uk", "me.uk", "net.uk", "sch.uk",
    "co.in", "net.in", "org.in", "gen.in", "firm.in", "ind.in",
    "com.au", "net.au", "org.au", "edu.au", "gov.au", "id.au",
    "co.nz", "net.nz", "org.nz", "co.za", "org.za", "net.za",
    "com.br", "net.br", "org.br", "com.mx", "com.ar", "com.co", "com.pe",
    "com.cn", "net.cn", "org.cn", "gov.cn", "com.hk", "com.sg", "com.my",
    "com.tw", "com.pk", "com.bd", "com.np", "com.sa", "com.eg", "com.ng",
    "co.jp", "ne.jp", "or.jp", "co.kr", "or.kr", "com.tr", "com.ua", "com.ru",
    "co.il", "co.th", "co.id", "com.vn", "com.ph", "co.ke", "com.gh",
    "gov.in", "nic.in", "res.in", "edu.in", "ac.in", "co.ae", "com.qa",
})

# Digits and letter pairs used to make a lookalike that reads like the brand.
_HOMOGLYPHS = str.maketrans({
    "0": "o", "1": "l", "3": "e", "4": "a", "5": "s", "7": "t", "8": "b",
    "9": "g", "6": "b",
})
_LETTER_PAIRS = (("rn", "m"), ("vv", "w"), ("cl", "d"), ("ii", "u"))


def _normalise(domain):
    """Fold digit substitutions and common letter-pair tricks."""
    text = domain.lower().translate(_HOMOGLYPHS)
    for pair, letter in _LETTER_PAIRS:
        text = text.replace(pair, letter)
    return text


def _load_popular():
    """Return {domain: rank} for the bundled list (the file is rank-ordered)."""
    if not DATA_FILE.exists():
        return {}
    ranked = {}
    with DATA_FILE.open(encoding="utf-8") as handle:
        for rank, line in enumerate(handle, start=1):
            line = line.strip().lower()
            if line and not line.startswith("#") and line not in ranked:
                ranked[line] = rank
    return ranked


POPULAR = _load_popular()

# Normalised form -> (popular domain, rank), best rank wins.
POPULAR_NORMALISED = {}
for _domain, _rank in POPULAR.items():
    _key = _normalise(_domain)
    if _key not in POPULAR_NORMALISED or _rank < POPULAR_NORMALISED[_key][1]:
        POPULAR_NORMALISED[_key] = (_domain, _rank)

# Length buckets keep the nearest-neighbour scan cheap: with a 2-edit budget
# only lengths within two characters can match.
POPULAR_BY_LENGTH = {}
for _normalised, (_domain, _rank) in POPULAR_NORMALISED.items():
    POPULAR_BY_LENGTH.setdefault(len(_normalised), []).append((_normalised, _domain, _rank))


def public_suffix(domain):
    """Best-effort public suffix of a registrable domain ('.com', '.co.uk')."""
    parts = domain.split(".")
    if len(parts) >= 2 and ".".join(parts[-2:]) in MULTI_PART_SUFFIXES:
        return ".".join(parts[-2:])
    return parts[-1] if parts else ""


def registrable_domain(host):
    """eTLD+1 for a host: 'mail.google.com' -> 'google.com'."""
    host = (host or "").lower().strip(".")
    if not host or host.replace(".", "").isdigit():
        return ""
    parts = host.split(".")
    if len(parts) <= 2:
        return host
    if ".".join(parts[-2:]) in MULTI_PART_SUFFIXES:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:])


def damerau_levenshtein(a, b, max_distance=MAX_DISTANCE):
    """
    Edit distance where a transposition counts as one edit (the usual
    'gogole' -> 'google' typo). Returns max_distance + 1 once the distance is
    known to be larger than the budget, which is what makes the scan fast.
    """
    if a == b:
        return 0
    if abs(len(a) - len(b)) > max_distance:
        return max_distance + 1

    previous_previous = None
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, start=1):
        current = [i]
        best_in_row = current[0]
        for j, char_b in enumerate(b, start=1):
            cost = 0 if char_a == char_b else 1
            value = min(
                previous[j] + 1,            # deletion
                current[j - 1] + 1,         # insertion
                previous[j - 1] + cost,     # substitution
            )
            if (
                previous_previous is not None
                and i > 1
                and j > 1
                and char_a == b[j - 2]
                and a[i - 2] == char_b
            ):
                value = min(value, previous_previous[j - 2] + 1)  # transposition
            current.append(value)
            best_in_row = min(best_in_row, value)
        if best_in_row > max_distance:
            return max_distance + 1
        previous_previous, previous = previous, current
    return previous[-1]


def _result(flagged, resembles=None, reason="", source="model", distance=None,
            confidence=0.0, allowlisted=False):
    return {
        "flagged": bool(flagged),
        "resembles": resembles,
        "reason": reason,
        "source": source,
        "distance": distance,
        "confidence": confidence,
        "allowlisted": bool(allowlisted),
    }


@functools.lru_cache(maxsize=4096)
def _lookup(domain):
    """Nearest popular domain for a registrable domain that is not popular."""
    normalised = _normalise(domain)
    suffix = public_suffix(domain)
    best = None  # (distance, popular domain, normalised popular)

    for length in range(len(normalised) - MAX_DISTANCE, len(normalised) + MAX_DISTANCE + 1):
        for candidate_normalised, candidate, rank in POPULAR_BY_LENGTH.get(length, ()):
            if len(candidate) < MIN_LENGTH_FOR_DISTANCE_1:
                continue
            if rank > MAX_RANK_FOR_DISTANCE_1:
                continue
            distance = damerau_levenshtein(normalised, candidate_normalised)
            if distance == 0:
                return (0, candidate, candidate_normalised)
            if distance > MAX_DISTANCE:
                continue
            if distance == 2:
                # Two edits on a short name is noise, it only counts against the
                # most famous domains, and it must stay inside the same public
                # suffix so github.io is not "github.com".
                if len(candidate) < MIN_LENGTH_FOR_DISTANCE_2:
                    continue
                if rank > MAX_RANK_FOR_DISTANCE_2:
                    continue
                if public_suffix(candidate) != suffix:
                    continue
                # A brand with a word glued on ("onrender.com" vs
                # "render.com", "unacademy.com" vs "academy.com") is a
                # different business, not a typo.
                if candidate_normalised in normalised or normalised in candidate_normalised:
                    continue
            if best is None or distance < best[0]:
                best = (distance, candidate, candidate_normalised)
    return best


def check_url(url):
    """
    Return the typosquat verdict for a URL:

        {flagged, resembles, reason, source, distance, confidence, allowlisted}
    """
    if not POPULAR:
        return _result(False, None, "popular-domain list not bundled", source="unavailable")

    host = split_url(url)[1]
    domain = registrable_domain(host)
    if not domain:
        return _result(False, None, "not a domain name (IP address or empty host)")

    if domain in POPULAR:
        return _result(
            False, domain,
            f"{domain} is a known popular domain",
            source="popular-domain-allowlist",
            confidence=CONFIDENCE_ALLOWLIST,
            allowlisted=True,
        )

    match = _lookup(domain)
    if match is None:
        return _result(False, None, "no lookalike of a popular domain")

    distance, resembles, _ = match
    if distance == 0:
        return _result(
            True, resembles,
            f"{domain} imitates {resembles} using lookalike characters",
            source="typosquat-guard", distance=0, confidence=CONFIDENCE_HOMOGLYPH,
        )
    if distance == 1:
        return _result(
            True, resembles,
            f"{domain} is one character away from {resembles}",
            source="typosquat-guard", distance=1, confidence=CONFIDENCE_DISTANCE_1,
        )
    return _result(
        True, resembles,
        f"{domain} is two characters away from {resembles}",
        source="typosquat-guard", distance=2, confidence=CONFIDENCE_DISTANCE_2,
    )
