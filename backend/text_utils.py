"""
Shared text helpers for ClaimCheck.

Used by retrieval.py, evidence_llm_evaluator.py and main.py so that all three
tokenise, stem and measure relevance in exactly the same way.
"""

from __future__ import annotations

import math
import re


# ============================================================
# WORD LISTS
# ============================================================

TYPO_FIXES = {
    "celcius": "celsius",
    "celsious": "celsius",
    "celcious": "celsius",
    "centigrade": "celsius",
    "farenheit": "fahrenheit",
    "farhenheit": "fahrenheit",
    "temprature": "temperature",
    "tempature": "temperature",
}

STOPWORDS = frozenset(
    """
    a an the and or but if then than so of to in on at by for with from as
    into onto over under is are was were be been being am do does did done
    has have had having it its this that these those there their they them
    he she his her we you your i me my our not no nor can could should would
    may might will shall also very about above below up down out off again
    further once only own same such too just more most other some any each
    few both all every many much what which who whom whose when where why
    how while during before after between through per via yet still even ever
    dont doesnt didnt isnt arent wasnt werent cant wont cannot
    """.split()
)

UNIT_WORDS = frozenset(
    """
    celsius fahrenheit kelvin degree degrees percent hour hours minute minutes
    second seconds day days week weeks month months year years km kilometer
    kilometers kilometre kilometres meter meters metre metres mile miles kg
    kilogram kilograms gram grams pound pounds atm atmosphere atmospheres pa
    kpa bar psi mmhg
    """.split()
)

GENERIC_WORDS = frozenset(
    """
    point temperature claim called known said true false fact exactly
    approximately around roughly nearly always never really actually
    """.split()
)

CONDITION_WORDS = frozenset(
    """
    sea level altitude altitudes elevation pressure atmospheric standard
    normal conditions condition mountain mountains high higher low lower
    summit
    """.split()
)


# ============================================================
# NORMALISATION / STEMMING
# ============================================================

def fix_typos(text: str) -> str:
    """Replace a few very common misspellings (case-insensitive)."""

    if not text:
        return ""

    def _replace(match: re.Match) -> str:
        return TYPO_FIXES[match.group(0).lower()]

    pattern = r"\b(?:" + "|".join(TYPO_FIXES) + r")\b"

    return re.sub(pattern, _replace, text, flags=re.IGNORECASE)


def clean_claim_text(claim: str) -> str:
    """
    Trim a claim typed by a user: collapse whitespace and strip wrapping
    quotation marks (people often paste claims inside quotes).
    """

    text = re.sub(r"\s+", " ", (claim or "")).strip()

    quote_pairs = {
        '"': '"',
        "'": "'",
        "\u201c": "\u201d",
        "\u2018": "\u2019",
        "\u00ab": "\u00bb",
    }

    changed = True

    while changed and len(text) >= 2:
        changed = False

        closing = quote_pairs.get(text[0])

        if closing and text[-1] == closing:
            text = text[1:-1].strip()
            changed = True

    return text


def stem(word: str) -> str:
    """A tiny suffix stripper: boils/boiling/boiled -> boil."""

    word = word.lower()

    if len(word) > 4:
        if word.endswith("ing"):
            word = word[:-3]
        elif word.endswith("ed"):
            word = word[:-2]
        elif word.endswith("es"):
            word = word[:-2]
        elif word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]

    if len(word) > 3 and word.endswith("e"):
        word = word[:-1]

    return word


PROPERTY_STEMS = frozenset({"boil", "freez", "melt", "frozen"})

CONDITION_STEMS = frozenset(stem(word) for word in CONDITION_WORDS)


def content_terms(text: str, *, subject_only: bool = False) -> set[str]:
    """
    Meaningful stemmed words of a text.

    Stop words, unit words, generic words and numbers are removed.
    With subject_only=True the property words (boil/freeze/melt) and
    condition words (sea level, altitude, pressure ...) are removed as well,
    which leaves the *subject* of a claim (e.g. "water").
    """

    text = fix_typos((text or "").lower())
    text = text.replace("'", "").replace("\u2019", "")

    terms: set[str] = set()

    for word in re.findall(r"[a-z]+", text):

        if len(word) < 2:
            continue

        if (
            word in STOPWORDS
            or word in UNIT_WORDS
            or word in GENERIC_WORDS
        ):
            continue

        stemmed = stem(word)

        if subject_only and (
            stemmed in PROPERTY_STEMS
            or stemmed in CONDITION_STEMS
            or word in CONDITION_WORDS
        ):
            continue

        terms.add(stemmed)

    return terms


def required_terms(total: int) -> int:
    """How many of a claim's terms a sentence must contain to be relevant."""

    if total <= 0:
        return 0

    return max(1, math.ceil(0.6 * total))


def jaccard(first: set[str], second: set[str]) -> float:
    """Set similarity in [0, 1]."""

    if not first or not second:
        return 0.0

    return len(first & second) / len(first | second)


# ============================================================
# SENTENCE SPLITTING
# ============================================================

_ABBREVIATIONS = (
    "e.g.",
    "i.e.",
    "vs.",
    "etc.",
    "approx.",
    "dr.",
    "mr.",
    "mrs.",
    "ms.",
    "st.",
    "no.",
    "fig.",
    "c.",
    "ca.",
)


def split_sentences(text: str) -> list[str]:
    """Split text into sentences without breaking on common abbreviations."""

    if not text:
        return []

    pieces = re.split(r"(?<=[.!?])\s+", text.strip())

    sentences: list[str] = []

    for piece in pieces:

        piece = piece.strip()

        if not piece:
            continue

        if sentences and sentences[-1].lower().endswith(_ABBREVIATIONS):
            sentences[-1] = sentences[-1] + " " + piece
        else:
            sentences.append(piece)

    return sentences
