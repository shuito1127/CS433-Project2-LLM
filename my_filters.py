"""
Heuristic document-selection filters for Q2b (FineWeb filtering).
Each filter has signature (document: str, record: dict) -> bool and NEVER modifies the text.
Zero neural-network FLOPs (data_flops = 0).

FineWeb raw record fields (see scripts/prepare_data.py):
    text, url, language_score, token_count
"""

import re

_URL_STEM_RE = re.compile(
    r"(?:\.edu\b|wikipedia\.org|wikibooks\.org|stackexchange\.com|stackoverflow\.com|"
    r"mathoverflow\.net|mathworld\.wolfram\.com|brilliant\.org|khanacademy\.org|"
    r"github\.com|gitlab\.com|arxiv\.org|python\.org|scipy\.org|numpy\.org|pytorch\.org|"
    r"readthedocs\.io|geeksforgeeks\.org|realpython\.com|tutorialspoint\.com|"
    r"docs\.|/math/|/python/|/tutorial|/lecture|/course|/problem)",
    re.IGNORECASE,
)

_TEXT_STEM_RE = re.compile(
    r"\b(?:theorem|equation|algorithm|derivative|integral|probability|polynomial|"
    r"matrix|python|calculate|formula|proof|integer|fraction|algebra|geometry|"
    r"recursion|complexity|factorial|prime|modulo|logarithm|function|variable)\b"
    r"|(?:\bdef\s+\w+\s*\()|(?:\bimport\s+\w+)",
    re.IGNORECASE,
)

_HTTP_RE = re.compile(r"https?://", re.IGNORECASE)


def _text_hygiene(document: str, min_alpha: float = 0.65) -> bool:
    n = len(document)
    if n < 400:
        return False
    # Fast sample of first 4000 chars for speed on long documents
    sample = document[:4000]
    sn = len(sample)
    alpha = sum(c.isalpha() for c in sample)
    if alpha / sn < min_alpha:
        return False
    upper = sum(c.isupper() for c in sample)
    if alpha > 0 and upper / alpha > 0.20:
        return False
    # Reject link-farm / navigation boilerplate
    if len(_HTTP_RE.findall(sample)) > 5:
        return False
    lines = [ln for ln in sample.splitlines() if ln.strip()]
    if not lines or (sn / len(lines)) < 35:
        return False
    return True


def fineweb_hq(document: str, record: dict) -> bool:
    """General English quality + length + text-hygiene filter on FineWeb."""
    lang = record.get("language_score")
    if lang is not None and lang < 0.92:
        return False
    tok = record.get("token_count")
    if tok is not None and (tok < 200 or tok > 8000):
        return False
    return _text_hygiene(document, min_alpha=0.65)


def fineweb_stem(document: str, record: dict) -> bool:
    """Educational / STEM / coding heuristic filter on FineWeb."""
    lang = record.get("language_score")
    if lang is not None and lang < 0.90:
        return False
    tok = record.get("token_count")
    if tok is not None and (tok < 150 or tok > 8000):
        return False
    if not _text_hygiene(document, min_alpha=0.55):
        return False
    url = record.get("url") or ""
    if _URL_STEM_RE.search(url):
        return True
    # Otherwise require at least 2 distinct STEM/coding terms in the first 6000 chars
    matches = {m.group(0).lower().strip() for m in _TEXT_STEM_RE.finditer(document[:6000])}
    return len(matches) >= 2
