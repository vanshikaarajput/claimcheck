"""
Evidence evaluator for ClaimCheck.

Every evidence sentence is classified against a claim as SUPPORT, CONTRADICT or
IRRELEVANT, with a strength (DIRECT, STRONG or WEAK) and a reason.

The evaluator works in layers:

1. Deterministic rules (numbers bound to the right property, units, standard
   conditions such as 1 atm, historical statements, universal claims, explicit
   "this is false" statements, definitions/mentions).
2. A relevance gate: a sentence that is not about the claim's subject is
   IRRELEVANT and never reaches the LLM.
3. Ollama as a semantic fallback, only for relevant sentences the rules could
   not classify. Its output is validated, capped and never trusted blindly.

Every public result is a dict that always contains
``classification``, ``strength`` and ``reason`` (plus ``method`` and ``tag``).
"""

from __future__ import annotations

import json
import os
import re
import time

import httpx

from text_utils import (
    clean_claim_text,
    content_terms,
    fix_typos,
    required_terms,
)


OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
OLLAMA_TIMEOUT_SECONDS = float(os.getenv("OLLAMA_TIMEOUT_SECONDS", "45"))
OLLAMA_COOLDOWN_SECONDS = 30.0

VALID_LABELS = {
    "SUPPORT",
    "CONTRADICT",
    "IRRELEVANT",
}

VALID_STRENGTHS = {
    "DIRECT",
    "STRONG",
    "WEAK",
}

_LLM_CACHE: dict[tuple[str, str], dict] = {}
_LLM_CACHE_LIMIT = 512
_ollama_unavailable_until = 0.0


# ============================================================
# RESULT HELPERS
# ============================================================

def _result(
    classification: str,
    strength: str,
    reason: str,
    method: str = "rule",
    tag: str = "",
) -> dict:
    return {
        "classification": classification,
        "strength": strength,
        "reason": reason,
        "method": method,
        "tag": tag,
    }


def _finalize(result: dict) -> dict:
    """Guarantee classification / strength / reason are always valid."""

    classification = str(
        result.get("classification", "IRRELEVANT")
    ).strip().upper()

    strength = str(
        result.get("strength", "WEAK")
    ).strip().upper()

    reason = str(result.get("reason", "")).strip()

    if classification not in VALID_LABELS:
        classification = "IRRELEVANT"

    if strength not in VALID_STRENGTHS:
        strength = "WEAK"

    if classification == "IRRELEVANT":
        strength = "WEAK"

    if not reason:
        reason = (
            "Insufficient information to classify this "
            "evidence confidently."
        )

    final = {
        "classification": classification,
        "strength": strength,
        "reason": reason,
        "method": str(result.get("method", "rule")),
        "tag": str(result.get("tag", "")),
    }

    if result.get("llm_error"):
        final["llm_error"] = str(result["llm_error"])

    return final


# ============================================================
# BASIC TEXT HELPERS
# ============================================================

_DEGREE_CELSIUS = re.compile(r"(\d)\s*[\u00b0\u00ba\u02da]\s*c\b")
_DEGREE_FAHRENHEIT = re.compile(r"(\d)\s*[\u00b0\u00ba\u02da]\s*f\b")


def normalize_text(text: str) -> str:
    """
    Normalise text for deterministic checks.

    Lower-cases, fixes common typos (celcius) and rewrites temperature units
    to a single form: "100 Â°C", "100 degrees Celsius", "100 degree celcius"
    all become "100 celsius".
    """

    text = fix_typos((text or "").lower())

    text = text.replace("\u2212", "-")
    text = text.replace("\u2013", "-")
    text = text.replace("\u2014", "-")
    text = text.replace("\u2019", "'")

    text = _DEGREE_CELSIUS.sub(r"\1 celsius", text)
    text = _DEGREE_FAHRENHEIT.sub(r"\1 fahrenheit", text)

    text = re.sub(
        r"\bdegrees?\s+(?:celsius|c)\b",
        "celsius",
        text,
    )

    text = re.sub(
        r"\bdegrees?\s+(?:fahrenheit|f)\b",
        "fahrenheit",
        text,
    )

    text = re.sub(
        r"\bdegrees?\s+kelvin\b|\bkelvins?\b",
        "kelvin",
        text,
    )

    text = text.replace("\u00b0", " degrees ")

    text = re.sub(r"\bper\s?cent\b", "percent", text)

    text = re.sub(r"\s+", " ", text)

    return text.strip()


def extract_numbers(text: str) -> list[float]:
    """Extract numerical values (e.g. 100, 93.4, 2,000) from text."""

    numbers = re.findall(
        r"(?<![\w.])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?",
        text,
    )

    return [
        float(number.replace(",", ""))
        for number in numbers
    ]


def contains_any(
    text: str,
    terms: list[str]
) -> bool:
    """Check whether any term appears in text."""

    return any(
        term in text
        for term in terms
    )


def _has_term(text: str, term: str) -> bool:
    """Whole-word (plural tolerant) match: 'men' does not match 'women'."""

    return bool(
        re.search(
            r"(?<![a-z])" + re.escape(term) + r"(?:s|es)?(?![a-z])",
            text,
        )
    )


# ============================================================
# CONDITION DETECTION (time of day, age group, sex)
# ============================================================

def get_condition_groups() -> list[set[str]]:
    """
    Groups of mutually different conditions.

    If the claim and the evidence contain different members of the same group
    they must not be treated as contradicting each other.

    Pressure / altitude conditions are handled by ``condition_class``.
    """

    return [
        {
            "morning",
            "afternoon",
            "evening",
            "night"
        },
        {
            "children",
            "child",
            "adults",
            "adult"
        },
        {
            "men",
            "women",
            "male",
            "female"
        }
    ]


def extract_conditions(
    text: str
) -> dict[str, set[str]]:
    """Extract whole-word conditions from text."""

    normalized = normalize_text(text)

    conditions = {}

    for index, group in enumerate(get_condition_groups()):

        found = {
            term
            for term in group
            if _has_term(normalized, term)
        }

        if found:
            conditions[str(index)] = found

    return conditions


def are_conditions_conflicting(
    claim: str,
    sentence: str
) -> bool:
    """Detect clearly different conditions (e.g. adults vs children)."""

    claim_conditions = extract_conditions(claim)
    sentence_conditions = extract_conditions(sentence)

    for group_id, claim_values in claim_conditions.items():

        sentence_values = sentence_conditions.get(group_id, set())

        if not sentence_values:
            continue

        if claim_values.intersection(sentence_values):
            continue

        return True

    return False


# ============================================================
# PRESSURE / ALTITUDE CONTEXT
# ============================================================

_NONSTANDARD_PATTERNS = [
    re.compile(pattern)
    for pattern in (
        r"\baltitudes?\b",
        r"\belevations?\b",
        r"\bmountains?\b",
        r"\bsummit\b",
        r"\bmount\s+[a-z]+",
        r"\bvacuum\b",
        r"\bpressure cooker",
        r"\bpressuri[sz]ed\b",
        r"\b(?:reduced|increased|lower|higher|high|low)\s+(?:atmospheric\s+)?pressure\b",
        r"\babove sea[- ]level\b",
        r"\bbelow sea[- ]level\b",
        r"\b\d[\d,]*\s*(?:m|meters?|metres?|feet|ft)\s+above\b",
    )
]

_STANDARD_PATTERNS = [
    re.compile(pattern)
    for pattern in (
        r"\bstandard (?:atmospheric )?pressure\b",
        r"\bstandard atmosphere\b",
        r"\bnormal (?:atmospheric )?pressure\b",
        r"\bstandard conditions\b",
        r"\bone atm\b",
        r"(?<!above )(?<!below )\bsea[- ]level\b",
        r"\bat atmospheric pressure\b",
    )
]

_PRESSURE_TO_ATM = {
    "atm": 1.0,
    "pa": 1 / 101325.0,
    "kpa": 1 / 101.325,
    "bar": 1 / 1.01325,
    "psi": 1 / 14.696,
    "mmhg": 1 / 760.0,
}


def condition_class(text_n: str, quantities: list[dict]) -> str | None:
    """
    Classify the pressure/altitude context of already-normalised text.

    Returns "standard" (1 atm, sea level, standard pressure), "nonstandard"
    (altitude, vacuum, other pressures), "mixed" (both) or None (unspecified).
    """

    standard = any(p.search(text_n) for p in _STANDARD_PATTERNS)
    nonstandard = any(p.search(text_n) for p in _NONSTANDARD_PATTERNS)

    for quantity in quantities:

        if quantity["dim"] != "pressure":
            continue

        atm = quantity["value"] * _PRESSURE_TO_ATM.get(
            quantity["unit"],
            1.0,
        )

        if abs(atm - 1.0) <= 0.02:
            standard = True
        else:
            nonstandard = True

    if standard and nonstandard:
        return "mixed"

    if nonstandard:
        return "nonstandard"

    if standard:
        return "standard"

    return None


# ============================================================
# QUANTITIES (value + unit)
# ============================================================

UNIT_MAP = {
    "celsius": ("celsius", "temperature"),
    "fahrenheit": ("fahrenheit", "temperature"),
    "kelvin": ("kelvin", "temperature"),
    "degree": ("degree", "temperature"),
    "degrees": ("degree", "temperature"),
    "percent": ("percent", "ratio"),
    "%": ("percent", "ratio"),
    "hour": ("hour", "time"),
    "hours": ("hour", "time"),
    "hr": ("hour", "time"),
    "hrs": ("hour", "time"),
    "minute": ("minute", "time"),
    "minutes": ("minute", "time"),
    "min": ("minute", "time"),
    "mins": ("minute", "time"),
    "second": ("second", "time"),
    "seconds": ("second", "time"),
    "day": ("day", "time"),
    "days": ("day", "time"),
    "week": ("week", "time"),
    "weeks": ("week", "time"),
    "month": ("month", "time"),
    "months": ("month", "time"),
    "year": ("year", "time"),
    "years": ("year", "time"),
    "km": ("kilometer", "length"),
    "kilometer": ("kilometer", "length"),
    "kilometers": ("kilometer", "length"),
    "kilometre": ("kilometer", "length"),
    "kilometres": ("kilometer", "length"),
    "meter": ("meter", "length"),
    "meters": ("meter", "length"),
    "metre": ("meter", "length"),
    "metres": ("meter", "length"),
    "mile": ("mile", "length"),
    "miles": ("mile", "length"),
    "kg": ("kilogram", "mass"),
    "kilogram": ("kilogram", "mass"),
    "kilograms": ("kilogram", "mass"),
    "gram": ("gram", "mass"),
    "grams": ("gram", "mass"),
    "pound": ("pound", "mass"),
    "pounds": ("pound", "mass"),
    "atm": ("atm", "pressure"),
    "atmosphere": ("atm", "pressure"),
    "atmospheres": ("atm", "pressure"),
    "pa": ("pa", "pressure"),
    "kpa": ("kpa", "pressure"),
    "bar": ("bar", "pressure"),
    "psi": ("psi", "pressure"),
    "mmhg": ("mmhg", "pressure"),
}

_NUMBER_RE = re.compile(
    r"(?<![\w.])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
)

_UNIT_AFTER_RE = re.compile(r"\s?(%|[a-z]+)")


def extract_quantities(text_n: str) -> list[dict]:
    """
    Extract numbers together with their unit from normalised text.

    Each quantity: value, unit, dim (temperature, pressure, time ...),
    start/end offsets and a ``year`` flag for bare 4-digit years.
    """

    quantities = []

    for match in _NUMBER_RE.finditer(text_n):

        raw = match.group(0)

        try:
            value = float(raw.replace(",", ""))
        except ValueError:
            continue

        unit = None
        dim = None
        end = match.end()

        unit_match = _UNIT_AFTER_RE.match(text_n, match.end())

        if unit_match and unit_match.group(1) in UNIT_MAP:
            unit, dim = UNIT_MAP[unit_match.group(1)]
            end = unit_match.end()

        is_year = (
            unit is None
            and "," not in raw
            and "." not in raw
            and 1000 <= value <= 2100
        )

        quantities.append({
            "value": value,
            "unit": unit,
            "dim": dim,
            "start": match.start(),
            "end": end,
            "year": is_year,
        })

    return quantities


def _celsius_candidates(quantity: dict) -> list[float]:
    """All Celsius values a temperature quantity could represent."""

    value = quantity["value"]
    unit = quantity["unit"]

    if unit == "celsius":
        return [value]

    if unit == "fahrenheit":
        return [(value - 32.0) * 5.0 / 9.0]

    if unit == "kelvin":
        return [value - 273.15]

    if unit == "degree":
        # "100 degrees" with no scale: Celsius or Fahrenheit.
        return [value, (value - 32.0) * 5.0 / 9.0]

    return []


def format_quantity(quantity: dict) -> str:
    """Human readable quantity for explanations."""

    value = f"{quantity['value']:g}"
    unit = quantity["unit"]

    if unit == "celsius":
        return f"{value} \u00b0C"

    if unit == "fahrenheit":
        return f"{value} \u00b0F"

    if unit == "kelvin":
        return f"{value} K"

    if unit == "percent":
        return f"{value}%"

    if unit == "degree":
        return f"{value} degrees"

    return f"{value} {unit}" if unit else value


def compare_quantities(
    claim_quantity: dict,
    evidence_quantities: list[dict],
    *,
    exact: bool,
    approximate: bool,
) -> str:
    """
    Compare the claimed value with the values stated in one evidence clause.

    Returns "match", "near" (close but not equal, not decisive), "far"
    (clearly different) or "incomparable" (different dimension/unit).
    """

    best = None

    for quantity in evidence_quantities:

        if quantity["dim"] != claim_quantity["dim"]:
            continue

        if claim_quantity["dim"] == "temperature":

            pairs = [
                abs(a - b)
                for a in _celsius_candidates(claim_quantity)
                for b in _celsius_candidates(quantity)
            ]

            if not pairs:
                continue

            difference = min(pairs)
            reference = max(
                abs(c)
                for c in _celsius_candidates(claim_quantity)
            )

            if exact:
                match_limit = 0.05
                near_limit = match_limit
            elif approximate:
                match_limit = max(2.0, 0.03 * reference)
                near_limit = max(5.0, 0.10 * reference)
            else:
                match_limit = 0.5
                near_limit = max(2.0, 0.05 * reference)

        else:

            if quantity["unit"] != claim_quantity["unit"]:
                continue

            difference = abs(
                quantity["value"] - claim_quantity["value"]
            )

            reference = max(
                abs(quantity["value"]),
                abs(claim_quantity["value"]),
                1e-9,
            )

            if exact:
                match_limit = 1e-9
                near_limit = match_limit
            elif approximate:
                match_limit = 0.03 * reference
                near_limit = 0.10 * reference
            else:
                match_limit = 0.005 * reference
                near_limit = 0.05 * reference

        if difference <= match_limit:
            level = 3
        elif difference <= near_limit:
            level = 2
        else:
            level = 1

        if best is None or level > best:
            best = level

    if best == 3:
        return "match"

    if best == 2:
        return "near"

    if best == 1:
        return "far"

    return "incomparable"


# ============================================================
# TEXT FEATURES: negation, universality, history, properties
# ============================================================

_NEGATION_RE = re.compile(
    r"\b(?:not|no|never|neither|nor|cannot|without|none)\b|n't\b"
)

_UNIVERSAL_RE = re.compile(
    r"\b(?:all|every|everyone|everybody|always|never|nobody|no one)\b"
)

_CONDITION_SCOPE_RE = re.compile(
    r"\b(?:every|any|all|each|different)\s+"
    r"(?:altitude|elevation|pressure|height|location|place|condition)s?\b"
    r"|\bregardless of\b|\bno matter\b|\beverywhere\b"
)

_EXACT_RE = re.compile(
    r"\b(?:exactly|only|at least|at most|minimum|maximum)\b"
)

_APPROXIMATE_RE = re.compile(
    r"\b(?:about|approximately|approx|around|roughly|nearly|almost|circa)\b|~"
)

_HEDGE_RE = re.compile(
    r"\b(?:may|might|could|possibly|perhaps|allegedly|reportedly|"
    r"supposedly|claimed|claims|believed|some believe|suggest|suggests|"
    r"suggested|rumou?red)\b"
)

PROPERTY_PATTERNS = {
    "boil": re.compile(r"\bboil\w*"),
    "freeze": re.compile(r"\b(?:freez\w*|frozen|melt\w*)"),
}

_HISTORICAL_CUES = [
    re.compile(pattern)
    for pattern in (
        r"\bhistorical(?:ly)?\b",
        r"\boriginally\b",
        r"\binitially\b",
        r"\bformerly\b",
        r"\bpreviously\b",
        r"\bat first\b",
        r"\bin the past\b",
        r"\bproposed\b",
        r"\bthe reverse of\b",
        r"\breversed\b",
        r"\binverted\b",
        r"\bsuperseded\b",
        r"\bobsolete\b",
        r"\bno longer\b",
        r"\bcenturies\b",
        r"\bcentury\b",
        r"\b(?:until|before|prior to)\s+\d{4}\b",
    )
]

_YEAR_RE = re.compile(r"\b(?:1[0-9]{3}|20[0-2][0-9])\b")
_PAST_BE_RE = re.compile(r"\b(?:was|were|had been)\b")
_CLAIM_PAST_RE = re.compile(
    r"\b(?:was|were|had been|did|ago|formerly|originally|"
    r"historically|previously|in the past)\b|\bcenturies\b|\bcentury\b"
)

_PRESENT_MARKER_RE = re.compile(
    r"\b(?:today|now|nowadays|currently|at present|presently|these days|"
    r"since then|has since|have since|however)\b"
)


def has_negation(text_n: str) -> bool:
    return bool(_NEGATION_RE.search(text_n))


def has_universal_scope(claim: str) -> bool:
    """Detect universal claims (whole words only: 'small' is not 'all')."""

    return bool(_UNIVERSAL_RE.search(normalize_text(claim)))


def claim_has_exact_requirement(claim: str) -> bool:
    """Determine whether a claim requires an exact quantity."""

    return bool(_EXACT_RE.search(normalize_text(claim)))


def detect_properties(text_n: str) -> set[str]:
    return {
        name
        for name, pattern in PROPERTY_PATTERNS.items()
        if pattern.search(text_n)
    }


def historical_end(text_n: str) -> int:
    """
    Character offset up to which a sentence describes the past.

    0 means the sentence is not historical. If a present-day marker
    ("today", "now", "currently") appears, only the text before it is
    historical, so mixed sentences keep their current-day part.
    """

    has_cue = any(p.search(text_n) for p in _HISTORICAL_CUES)

    if not has_cue and _YEAR_RE.search(text_n) and _PAST_BE_RE.search(text_n):
        has_cue = True

    if not has_cue:
        return 0

    marker = _PRESENT_MARKER_RE.search(text_n)

    if marker:
        return marker.start()

    return len(text_n)


# ============================================================
# SEGMENTS (clauses)
# ============================================================

_SEGMENT_BREAK_RE = re.compile(
    r";"
    r"|,\s+(?:(?:but|while|whereas|although|though|however|and)\s+)?"
    r"|\s+(?:but|while|whereas|although|though|however|and)\s+"
)


def split_segments(text_n: str) -> list[dict]:
    """Split normalised text into clauses, keeping character offsets."""

    segments = []
    position = 0

    def _add(start: int, end: int) -> None:
        raw = text_n[start:end]
        stripped = raw.strip()

        if not stripped:
            return

        offset = start + (len(raw) - len(raw.lstrip()))

        segments.append({
            "text": stripped,
            "start": offset,
            "end": offset + len(stripped),
        })

    for match in _SEGMENT_BREAK_RE.finditer(text_n):
        _add(position, match.start())
        position = match.end()

    _add(position, len(text_n))

    return segments


# ============================================================
# CLAIM / SENTENCE ANALYSIS
# ============================================================

def analyze_claim(claim: str) -> dict:
    """Pre-compute everything the numeric rules need about a claim."""

    norm = normalize_text(claim)
    quantities = extract_quantities(norm)

    primary = next(
        (
            q for q in quantities
            if q["dim"] not in (None, "pressure") and not q["year"]
        ),
        None,
    )

    scope_stripped = _CONDITION_SCOPE_RE.sub(" ", norm)
    explicit_scope = scope_stripped != norm

    cls = condition_class(scope_stripped, quantities)

    universal_conditions = explicit_scope or (
        bool(re.search(r"\balways\b", norm)) and cls is None
    )

    if universal_conditions:
        cls = None

    return {
        "norm": norm,
        "quantities": quantities,
        "primary": primary,
        "properties": detect_properties(norm),
        "subject": content_terms(claim, subject_only=True),
        "terms": content_terms(claim),
        "negated": has_negation(norm),
        "exact": bool(_EXACT_RE.search(norm)),
        "approximate": bool(_APPROXIMATE_RE.search(norm)),
        "universal": bool(_UNIVERSAL_RE.search(norm)),
        "universal_conditions": universal_conditions,
        "historical": bool(
            _CLAIM_PAST_RE.search(norm)
            or any(q["year"] for q in quantities)
        ),
        "condition": cls,
    }


def _property_label(properties: set[str]) -> str:
    if properties == {"boil"}:
        return "boiling point"

    if properties == {"freeze"}:
        return "freezing/melting point"

    return "stated quantity"


def _subject_ok(
    claim_info: dict,
    segment_text: str,
    sentence_terms: set[str],
    segment_properties: set[str],
) -> bool:
    """
    Is this clause about the claim's subject?

    The subject must appear in the clause. A clause with an elliptical
    subject ("... and boils at 100 Â°C") inherits it from the sentence, but
    only when nothing else sits in front of the property word.
    """

    subject = claim_info["subject"]

    if not subject:
        return False

    segment_terms = content_terms(segment_text)

    if len(subject & segment_terms) / len(subject) >= 0.6:
        return True

    if len(subject & sentence_terms) / len(subject) < 0.6:
        return False

    first_match = None

    for name in segment_properties:
        found = PROPERTY_PATTERNS[name].search(segment_text)

        if found and (first_match is None or found.start() < first_match):
            first_match = found.start()

    if first_match is None:
        return False

    return not content_terms(segment_text[:first_match])


def _segment_context(
    claim_info: dict,
    sentence_cls: str | None,
    segments: list[dict],
    quantities: list[dict],
) -> list[dict]:
    """Attach quantities and pressure context (own or carried) to clauses."""

    carried = None
    enriched = []

    for segment in segments:

        own = [
            q for q in quantities
            if segment["start"] <= q["start"] < segment["end"]
        ]

        own_cls = condition_class(segment["text"], own)

        measured = [
            q for q in own
            if q["dim"] not in (None, "pressure") and not q["year"]
        ]

        if own_cls and not measured:
            carried = own_cls

        cls = own_cls or carried

        if cls is None and sentence_cls in ("standard", "nonstandard"):
            cls = sentence_cls

        enriched.append({
            **segment,
            "quantities": own,
            "measured": measured,
            "cls": cls,
            "properties": detect_properties(segment["text"]),
        })

    return enriched


# ============================================================
# NUMERIC EVALUATION
# ============================================================

def numeric_evaluation(claim_info: dict, sentence: str) -> dict | None:
    """
    Classify a sentence against a numeric claim.

    Numbers are only compared when they are bound to the same property
    (boiling vs freezing), the same subject, the same unit dimension and
    compatible conditions, and when the clause is not merely historical.
    """

    primary = claim_info["primary"]

    if primary is None:
        return None

    if claim_info["negated"]:
        return None

    if len(claim_info["properties"]) > 1:
        return None

    if claim_info["condition"] == "mixed":
        return None

    sentence_n = normalize_text(sentence)

    if has_negation(sentence_n):
        return None

    quantities = extract_quantities(sentence_n)
    sentence_cls = condition_class(sentence_n, quantities)
    sentence_terms = content_terms(sentence)

    segments = _segment_context(
        claim_info,
        sentence_cls,
        split_segments(sentence_n),
        quantities,
    )

    hist_end = 0 if claim_info["historical"] else historical_end(sentence_n)

    label = _property_label(claim_info["properties"])
    claimed = format_quantity(primary)

    supports = []
    contradicts = []
    weak_notes = []
    universal_specific = False

    for segment in segments:

        same_dimension = [
            q for q in segment["measured"]
            if q["dim"] == primary["dim"]
        ]

        if not same_dimension:
            continue

        # ----- Is this clause about the same subject and property? -----
        if claim_info["properties"]:

            if segment["properties"] != claim_info["properties"]:
                continue

            if not _subject_ok(
                claim_info,
                segment["text"],
                sentence_terms,
                segment["properties"],
            ):
                continue

        else:

            if segment["properties"]:
                continue

            hits = len(claim_info["terms"] & content_terms(segment["text"]))

            if hits < required_terms(len(claim_info["terms"])):
                continue

        comparison = compare_quantities(
            primary,
            same_dimension,
            exact=claim_info["exact"],
            approximate=claim_info["approximate"],
        )

        if comparison == "incomparable":
            continue

        found = ", ".join(format_quantity(q) for q in same_dimension)

        historical = segment["start"] < hist_end

        # ----- Historical clause: never decisive for a present claim -----
        if historical:

            if comparison == "match":
                weak_notes.append(
                    _result(
                        "SUPPORT",
                        "WEAK",
                        (
                            f"The sentence gives {found} for the {label}, "
                            "but it describes a historical definition or "
                            "past state, so it is not current evidence."
                        ),
                        tag="historical",
                    )
                )
            else:
                weak_notes.append(
                    _result(
                        "IRRELEVANT",
                        "WEAK",
                        (
                            "The sentence describes a historical or "
                            "superseded value and does not contradict a "
                            "present-day claim."
                        ),
                        tag="historical",
                    )
                )

            continue

        # ----- Universal claims over all conditions -----
        if claim_info["universal_conditions"]:

            if comparison == "far":
                contradicts.append(
                    _result(
                        "CONTRADICT",
                        "DIRECT",
                        (
                            f"The claim says {claimed} under all conditions, "
                            f"but the evidence gives {found} for the {label}"
                            + (
                                " under different conditions"
                                if segment["cls"] == "nonstandard"
                                else ""
                            )
                            + ", which is a counterexample."
                        ),
                        tag="universal_counterexample",
                    )
                )

            elif comparison == "match":
                universal_specific = True

            continue

        # ----- Condition compatibility (1 atm / sea level / altitude) -----
        claim_cls = claim_info["condition"]
        segment_cls = segment["cls"]

        if segment_cls == "mixed":
            continue

        if segment_cls == "nonstandard" and claim_cls != "nonstandard":
            weak_notes.append(
                _result(
                    "IRRELEVANT",
                    "WEAK",
                    (
                        "The evidence describes a different condition "
                        "(for example high altitude or non-standard "
                        "pressure) from the claim."
                    ),
                    tag="condition_mismatch",
                )
            )
            continue

        if segment_cls == "standard" and claim_cls == "nonstandard":
            weak_notes.append(
                _result(
                    "IRRELEVANT",
                    "WEAK",
                    (
                        "The evidence describes standard conditions while "
                        "the claim names a different condition."
                    ),
                    tag="condition_mismatch",
                )
            )
            continue

        both_nonstandard = (
            segment_cls == "nonstandard" and claim_cls == "nonstandard"
        )

        strength = "STRONG"

        if segment_cls == "standard":
            strength = "DIRECT"

        if comparison == "match":

            if both_nonstandard:
                strength = "STRONG"

            qualification = (
                " at standard pressure"
                if segment_cls == "standard"
                else ""
            )

            supports.append(
                _result(
                    "SUPPORT",
                    strength,
                    (
                        f"The evidence gives {found} for the {label}"
                        f"{qualification}, matching the claimed {claimed}."
                    ),
                    tag="numeric_match",
                )
            )

        elif comparison == "far":

            if both_nonstandard:
                # Different altitudes/pressures cannot be compared safely.
                continue

            qualification = (
                " at standard pressure"
                if segment_cls == "standard"
                else ""
            )

            contradicts.append(
                _result(
                    "CONTRADICT",
                    strength,
                    (
                        f"The evidence gives {found} for the {label}"
                        f"{qualification}, which differs from the "
                        f"claimed {claimed}."
                    ),
                    tag="numeric_mismatch",
                )
            )

        else:

            weak_notes.append(
                _result(
                    "IRRELEVANT",
                    "WEAK",
                    (
                        f"The evidence gives {found}, which is close to but "
                        f"not the same as the claimed {claimed}; this is "
                        "not decisive."
                    ),
                    tag="near_miss",
                )
            )

    if supports and contradicts:
        return None

    def _best(results: list[dict]) -> dict:
        for wanted in ("DIRECT", "STRONG"):
            for item in results:
                if item["strength"] == wanted:
                    return item
        return results[0]

    if supports:
        return _best(supports)

    if contradicts:
        return _best(contradicts)

    if universal_specific:
        return _result(
            "IRRELEVANT",
            "WEAK",
            (
                "The evidence confirms the value only for specific "
                "conditions, which does not establish a claim about "
                "all conditions."
            ),
            tag="universal_specific_only",
        )

    if weak_notes:
        for preferred in ("SUPPORT",):
            for item in weak_notes:
                if item["classification"] == preferred:
                    return item
        return weak_notes[0]

    return None


# ============================================================
# UNIVERSAL CLAIMS
# ============================================================

_VARIATION_CUE_RE = re.compile(
    r"\b(?:vary|varies|varying|depend|depends|depending|dependent|"
    r"decrease|decreases|decreasing|lower|lowers|reduced|reduce|reduces|"
    r"drop|drops|fall|falls|increase|increases|increasing|higher|"
    r"change|changes|changing)\b"
)

_VARIATION_VARIABLE_RE = re.compile(
    r"\b(?:altitudes?|elevations?|pressures?|heights?|mountains?|summit)\b"
)

_GENERIC_SUBJECT_RE = re.compile(
    r"\b(?:liquids?|substances?|fluids?|compounds?|solvents?|"
    r"boiling points?)\b"
)


def variation_counterexample(claim_info: dict, sentence: str) -> dict | None:
    """
    A claim that a value holds under ALL conditions is contradicted by a
    sentence stating that the property varies with pressure or altitude.
    """

    if not claim_info["universal_conditions"]:
        return None

    if not claim_info["properties"]:
        return None

    sentence_n = normalize_text(sentence)

    if has_negation(sentence_n):
        return None

    if not claim_info["historical"] and historical_end(sentence_n):
        return None

    if detect_properties(sentence_n) != claim_info["properties"]:
        return None

    if not _VARIATION_CUE_RE.search(sentence_n):
        return None

    if not _VARIATION_VARIABLE_RE.search(sentence_n):
        return None

    subject = claim_info["subject"]
    sentence_terms = content_terms(sentence)

    subject_match = bool(subject) and (
        len(subject & sentence_terms) / len(subject) >= 0.6
    )

    if not subject_match and not _GENERIC_SUBJECT_RE.search(sentence_n):
        return None

    return _result(
        "CONTRADICT",
        "STRONG",
        (
            "The evidence states that the "
            f"{_property_label(claim_info['properties'])} varies with "
            "pressure or altitude, so it cannot be the same under all "
            "conditions."
        ),
        tag="universal_counterexample",
    )


_PARTIAL_SCOPE_TERMS = [
    "some ",
    "a person",
    "one person",
    "certain people",
    "some people",
    "some adults",
    "some children",
]


def contains_counterexample_to_universal(
    claim: str,
    sentence: str
) -> bool:
    """
    Detect explicit counterexamples to universal claims,
    including categorical chromosome-composition claims.
    """

    if not has_universal_scope(claim):
        return False

    claim_text = normalize_text(claim)
    sentence_text = normalize_text(sentence)

    # --------------------------------------------------
    # CATEGORICAL CHROMOSOME COUNTEREXAMPLES
    # --------------------------------------------------

    chromosome_claim = re.search(
        r"\b(?:all|every|each)\s+"
        r"(?P<group>(?:human\s+)?(?:males?|females?))\s+"
        r"(?:have|has|carry)\s+"
        r"(?P<karyotype>xx|xy|xxy|xxx|x0|xo)\s+"
        r"chromosomes?\b",
        claim_text,
    )

    if chromosome_claim:

        group = chromosome_claim.group("group")
        claimed_karyotype = chromosome_claim.group("karyotype")

        group_match = re.search(
            r"\b(?:males?|females?)\b",
            group,
        )

        if group_match:

            subject = group_match.group(0).rstrip("s")

            evidence_subject = re.search(
                rf"\b{subject}s?\b",
                sentence_text,
            )

            if evidence_subject:

                nearby_text = sentence_text[
                    evidence_subject.end():
                    evidence_subject.end() + 180
                ]

                evidence_karyotypes = set(
                    re.findall(
                        r"\b(?:xxy|xxx|xx|xy|x0|xo)\b",
                        nearby_text,
                    )
                )

                if re.search(
                    r"\bone x and one y\b",
                    nearby_text,
                ):
                    evidence_karyotypes.add("xy")

                if re.search(
                    r"\btwo x\b",
                    nearby_text,
                ):
                    evidence_karyotypes.add("xx")

                if any(
                    value != claimed_karyotype
                    for value in evidence_karyotypes
                ):
                    return True

    # --------------------------------------------------
    # EXISTING NUMERICAL COUNTEREXAMPLE LOGIC
    # --------------------------------------------------

    if not _EXACT_RE.search(claim_text):
        return False

    if not contains_any(sentence_text, _PARTIAL_SCOPE_TERMS):
        return False

    claim_numbers = extract_numbers(claim_text)
    sentence_numbers = extract_numbers(sentence_text)

    if not claim_numbers or not sentence_numbers:
        return False

    claim_number = claim_numbers[0]
    sentence_number = sentence_numbers[0]

    if (
        ("less than" in sentence_text or "fewer than" in sentence_text)
        and sentence_number <= claim_number
    ):
        return True

    if (
        ("more than" in sentence_text or "greater than" in sentence_text)
        and sentence_number >= claim_number
    ):
        return True

    if (
        sentence_number != claim_number
        and ("hours" in sentence_text or "hour" in sentence_text)
    ):
        return True

    return False

# ============================================================
# BOOLEAN WRAPPERS (kept for compatibility)
# ============================================================

def numerical_contradiction(claim: str, sentence: str) -> bool:
    """True when the sentence numerically contradicts the claim."""

    result = numeric_evaluation(analyze_claim(claim), sentence)

    return bool(
        result
        and result["classification"] == "CONTRADICT"
    )


def numerical_support(claim: str, sentence: str) -> bool:
    """True when the sentence numerically supports the claim."""

    result = numeric_evaluation(analyze_claim(claim), sentence)

    return bool(
        result
        and result["classification"] == "SUPPORT"
        and result["strength"] in {"DIRECT", "STRONG"}
    )


# ============================================================
# EXPLICIT CONTRADICTION
# ============================================================

_CONTRADICTION_PHRASES = [
    "scientifically disproven",
    "scientifically disproved",
    "has been disproven",
    "has been disproved",
    "is false",
    "are false",
    "is not true",
    "are not true",
    "is incorrect",
    "are incorrect",
    "is untrue",
    "are untrue",
    "is impossible",
    "are impossible",
    "is a myth",
    "are a myth",
    "is a misconception",
    "common misconception",
    "debunked",
    "disproven",
    "disproved",
    "contradicts the claim",
]


_META_WORDS_RE = re.compile(
    r"\b(?:myth|idea|belief|notion|misconception|common|scientifically)\b"
)


def explicit_contradiction(claim: str, sentence: str) -> bool:
    """
    Detect strong explicit contradiction language about THE claim.

    The sentence must be about the same proposition: it must contain most of
    the claim's meaningful terms AND most of the sentence itself must be made
    of the claim's terms. So "the myth that adding salt makes water boil
    faster was debunked" does not contradict "water boils at 100 degrees".
    """

    sentence_text = normalize_text(sentence)

    matched = [
        phrase
        for phrase in _CONTRADICTION_PHRASES
        if phrase in sentence_text
    ]

    if not matched:
        return False

    claim_terms = content_terms(claim)

    if not claim_terms:
        return False

    stripped = sentence_text

    for phrase in matched:
        stripped = stripped.replace(phrase, " ")

    stripped = _META_WORDS_RE.sub(" ", stripped)

    sentence_terms = content_terms(stripped)

    if not sentence_terms:
        return False

    shared = claim_terms & sentence_terms

    return (
        len(shared) >= 2
        and len(shared) / len(claim_terms) >= 0.7
        and len(shared) / len(sentence_terms) >= 0.5
    )


# ============================================================
# DEFINITION / MENTION DETECTION
# ============================================================

def is_definition_or_mention(claim: str, sentence: str) -> bool:
    """Detect sentences that merely define or mention a concept."""

    sentence_text = normalize_text(sentence)

    definition_patterns = [
        "is the idea that",
        "is an idea that",
        "refers to the idea",
        "refers to",
        "is defined as",
        "is a term for",
        "is the concept of",
        "is a concept",
        "is a belief that",
        "is the belief that"
    ]

    if contains_any(sentence_text, definition_patterns):
        return True

    media_patterns = [
        "studio album",
        "album by",
        "song by",
        "book by",
        "film by",
        "movie by"
    ]

    return contains_any(sentence_text, media_patterns)


# ============================================================
# RELEVANCE GATE
# ============================================================

def is_sentence_relevant(claim: str, sentence: str) -> bool:
    """
    Is the sentence about the claim at all?

    A sentence must contain at least 60% of the claim's meaningful terms.
    Anything else is off-topic and is never sent to the LLM.
    """

    terms = content_terms(claim)

    if not terms:
        return False

    hits = len(terms & content_terms(sentence))

    return hits >= required_terms(len(terms))

# ============================================================
# TAXONOMIC / CLASS INCLUSION
# ============================================================

_SIMPLE_CLASS_CLAIM_RE = re.compile(
    r"^\s*(?P<subject>[a-z][a-z-]*)\s+"
    r"(?:are|is)\s+(?:a|an\s+)?"
    r"(?P<class>[a-z][a-z-]*)\s*[.!?]*$"
)


def taxonomic_inclusion_support(claim: str, sentence: str) -> dict | None:
    """
    Recognise simple classification claims when evidence establishes
    that the claimed subject belongs to the stated class.
    """

    claim_n = normalize_text(claim)
    sentence_n = normalize_text(sentence)

    match = _SIMPLE_CLASS_CLAIM_RE.fullmatch(claim_n)

    if not match:
        return None

    subject = match.group("subject")
    class_name = match.group("class")

    if not _has_term(sentence_n, subject):
        return None

    if not _has_term(sentence_n, class_name):
        return None

    direct_relation = re.search(
        rf"\b{re.escape(subject)}\b.{{0,100}}"
        rf"\b(?:are|is|classified as|considered|known as)\b.{{0,80}}"
        rf"\b{re.escape(class_name)}\b",
        sentence_n,
    )

    inclusion_relation = re.search(
        rf"\b{re.escape(class_name)}\b.{{0,220}}"
        rf"\b(?:group|class|order|family|category|type)\b.{{0,100}}"
        rf"\b(?:include|includes|including|comprise|comprises)\b.{{0,100}}"
        rf"\b{re.escape(subject)}\b",
        sentence_n,
    )

    if direct_relation or inclusion_relation:
        return _result(
            "SUPPORT",
            "STRONG",
            (
                f"The evidence establishes that {subject} belongs "
                f"to the class {class_name}."
            ),
            tag="taxonomic_inclusion",
        )

    return None

# ============================================================
# DETERMINISTIC EVALUATION
# ============================================================

def deterministic_evaluation(claim: str, sentence: str) -> dict | None:
    """
    Handle cases that should NOT be delegated to the LLM.

    Returns a result when the rules are confident, otherwise None.
    """

    if not claim.strip() or not sentence.strip():

        return _result(
            "IRRELEVANT",
            "WEAK",
            "Claim or evidence sentence is empty.",
            tag="empty",
        )

    claim_info = analyze_claim(claim)

    taxonomy = taxonomic_inclusion_support(claim, sentence)

    if taxonomy is not None:
        return taxonomy

    # Different populations / times of day: not comparable.
    if are_conditions_conflicting(claim, sentence):

        return _result(
            "IRRELEVANT",
            "WEAK",
            (
                "The evidence describes a different condition "
                "from the claim."
            ),
            tag="condition_mismatch",
        )

    # Universal claim with an explicit counterexample.
    if contains_counterexample_to_universal(claim, sentence):

        return _result(
            "CONTRADICT",
            "STRONG",
            (
                "The evidence provides a counterexample "
                "to the universal claim."
            ),
            tag="universal_counterexample",
        )

    # "Always / at every altitude" claims vs. variation statements.
    variation = variation_counterexample(claim_info, sentence)

    if variation is not None:
        return variation

    # Numbers bound to the right property, unit, subject and conditions.
    numeric = numeric_evaluation(claim_info, sentence)

    if numeric is not None:
        return numeric

    sentence_n = normalize_text(sentence)

    sentence_is_historical = (
        not claim_info["historical"]
        and historical_end(sentence_n) > 0
    )

    if not sentence_is_historical and explicit_contradiction(claim, sentence):

        return _result(
            "CONTRADICT",
            "STRONG",
            (
                "The evidence explicitly states that the factual "
                "proposition in the claim is false."
            ),
            tag="explicit_contradiction",
        )

    if is_definition_or_mention(claim, sentence):

        return _result(
            "IRRELEVANT",
            "WEAK",
            (
                "The sentence defines or mentions the subject "
                "without establishing the claim."
            ),
            tag="mention",
        )

    if sentence_is_historical and is_sentence_relevant(claim, sentence):

        return _result(
            "IRRELEVANT",
            "WEAK",
            (
                "The sentence describes a historical or superseded "
                "situation, which cannot establish or refute a "
                "present-day claim."
            ),
            tag="historical",
        )

    return None


# ============================================================
# OLLAMA SEMANTIC FALLBACK
# ============================================================

def reset_ollama_state() -> None:
    """Clear the Ollama circuit breaker and the response cache."""

    global _ollama_unavailable_until

    _ollama_unavailable_until = 0.0
    _LLM_CACHE.clear()


def _fallback(reason: str, error: str) -> dict:
    return {
        "classification": "IRRELEVANT",
        "strength": "WEAK",
        "reason": reason,
        "method": "fallback",
        "tag": "llm_unavailable",
        "llm_error": error,
    }


def _build_prompt(claim: str, sentence: str) -> str:
    return f"""You are the semantic evidence evaluator for a fact-checking system.

CLAIM:
{claim}

EVIDENCE SENTENCE:
{sentence}

Decide whether the evidence sentence SUPPORTS the claim, CONTRADICTS the claim,
or is IRRELEVANT to it.

Rules:
1. Use ONLY the supplied sentence. Do not use outside knowledge.
2. SUPPORT or CONTRADICT only if the sentence is about the same subject,
   the same property AND the same conditions as the claim.
3. Qualifiers matter: pressure, altitude, dates, populations, experiments.
   A statement about different conditions is IRRELEVANT.
4. Historical, superseded or "originally / formerly / proposed" statements
   do NOT contradict a present-day claim. They are IRRELEVANT.
5. A title, a mention, a definition, a hypothetical or an opinion is IRRELEVANT.
6. If the sentence gives a different value for the same property under the
   same conditions, it CONTRADICTS the claim.
7. If you are unsure, answer IRRELEVANT.

"strength" is "STRONG" only if the sentence explicitly and unambiguously
settles the claim, otherwise "WEAK".

Return ONLY JSON in exactly this form:
{{"classification": "SUPPORT or CONTRADICT or IRRELEVANT", "strength": "STRONG or WEAK", "reason": "one short sentence"}}
"""


def _parse_llm_json(raw_output: str) -> dict | None:
    """Parse the model output; tolerate surrounding text. None if invalid."""

    candidates = [raw_output]

    match = re.search(r"\{.*\}", raw_output or "", re.DOTALL)

    if match:
        candidates.append(match.group(0))

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except (TypeError, ValueError):
            continue

        if isinstance(parsed, dict):
            return parsed

    return None


def evaluate_with_ollama(claim: str, sentence: str) -> dict:
    """
    Ask Ollama to classify one relevant sentence.

    Never raises. On any failure (Ollama down, timeout, HTTP error, invalid
    JSON, missing fields) it returns a safe IRRELEVANT / WEAK result marked
    method="fallback", so a verdict can never be built on a guess.
    """

    global _ollama_unavailable_until

    cache_key = (claim, sentence)

    if cache_key in _LLM_CACHE:
        return dict(_LLM_CACHE[cache_key])

    if time.monotonic() < _ollama_unavailable_until:
        return _fallback(
            "The semantic evaluator (Ollama) is currently unavailable.",
            "unavailable",
        )

    try:

        response = httpx.post(
            OLLAMA_URL,
            json={
                "model": MODEL,
                "prompt": _build_prompt(claim, sentence),
                "stream": False,
                "format": "json",
                "options": {
                    "temperature": 0
                }
            },
            timeout=OLLAMA_TIMEOUT_SECONDS,
        )

        response.raise_for_status()

        data = response.json()

    except httpx.TimeoutException:

        _ollama_unavailable_until = (
            time.monotonic() + OLLAMA_COOLDOWN_SECONDS
        )

        return _fallback(
            "The semantic evaluator (Ollama) timed out.",
            "timeout",
        )

    except httpx.ConnectError:

        _ollama_unavailable_until = (
            time.monotonic() + OLLAMA_COOLDOWN_SECONDS
        )

        return _fallback(
            "The semantic evaluator (Ollama) is not running.",
            "unavailable",
        )

    except httpx.HTTPError as error:

        print(f"Ollama HTTP error: {error}")

        return _fallback(
            "The semantic evaluator (Ollama) request failed.",
            "http_error",
        )

    except Exception as error:

        print(f"Ollama evaluation error: {error}")

        return _fallback(
            "The evidence could not be evaluated by Ollama.",
            "error",
        )

    raw_output = data.get("response", "") if isinstance(data, dict) else ""

    parsed = _parse_llm_json(raw_output)

    if parsed is None:

        return _fallback(
            "The semantic evaluator returned an unreadable answer.",
            "invalid_response",
        )

    classification = str(
        parsed.get("classification", "")
    ).strip().upper()

    if classification not in VALID_LABELS:

        return _fallback(
            "The semantic evaluator returned an invalid classification.",
            "invalid_response",
        )

    reason = str(parsed.get("reason", "")).strip() or (
        "The evidence sentence was semantically evaluated "
        "against the claim."
    )

    strength = str(parsed.get("strength", "WEAK")).strip().upper()

    # The LLM may never claim DIRECT strength, and may only be STRONG when
    # the sentence is not hedged and (for numeric claims) contains a number.
    if strength not in {"STRONG", "DIRECT"}:
        strength = "WEAK"
    else:
        strength = "STRONG"

    sentence_n = normalize_text(sentence)

    if _HEDGE_RE.search(sentence_n):
        strength = "WEAK"

    claim_has_number = any(
        not q["year"] for q in extract_quantities(normalize_text(claim))
    )

    if (
        classification == "SUPPORT"
        and claim_has_number
        and not extract_quantities(sentence_n)
    ):
        strength = "WEAK"

    if classification == "IRRELEVANT":
        strength = "WEAK"

    result = {
        "classification": classification,
        "strength": strength,
        "reason": reason,
        "method": "llm",
        "tag": "llm",
    }

    if len(_LLM_CACHE) >= _LLM_CACHE_LIMIT:
        _LLM_CACHE.clear()

    _LLM_CACHE[cache_key] = dict(result)

    return result


# ============================================================
# PUBLIC API
# ============================================================

def evaluate_sentence_with_llm(
    claim: str,
    sentence: str,
    allow_llm: bool = True,
) -> dict:
    """
    Evaluate one evidence sentence.

    Always returns a dict with ``classification``, ``strength`` and
    ``reason`` (plus ``method`` and ``tag``; ``llm_error`` when Ollama
    failed).
    """

    claim = clean_claim_text(claim)
    sentence = (sentence or "").strip()

    result = deterministic_evaluation(claim, sentence)

    if result is None:

        if not is_sentence_relevant(claim, sentence):

            result = _result(
                "IRRELEVANT",
                "WEAK",
                "The sentence is not about the subject of the claim.",
                tag="off_topic",
            )

        elif not allow_llm:

            result = _result(
                "IRRELEVANT",
                "WEAK",
                (
                    "The sentence was not assessed because the limit "
                    "of semantic evaluations was reached."
                ),
                method="skipped",
                tag="llm_skipped",
            )

        else:

            result = evaluate_with_ollama(claim, sentence)

    return _finalize(result)


def evaluate_sentences(
    claim: str,
    sentences: list[str]
) -> list[dict]:
    """Evaluate multiple evidence sentences independently."""

    results = []

    for sentence in sentences:

        result = evaluate_sentence_with_llm(claim, sentence)

        results.append({
            "sentence": sentence,
            "classification": result["classification"],
            "strength": result["strength"],
            "reason": result["reason"],
            "method": result["method"],
            "tag": result["tag"],
        })

    return results

