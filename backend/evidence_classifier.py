import re

from evidence import Evidence


STOP_WORDS = {
    "the",
    "is",
    "a",
    "an",
    "at",
    "to",
    "of",
    "and",
    "in",
    "on",
    "for",
    "that",
    "this",
    "under",
    "with",
    "from",
    "be",
    "are",
    "was",
    "were",
    "as",
    "by",
    "does",
    "do",
    "did",
    "has",
    "have",
    "had",
    "it",
    "its",
    "than",
    "into",
    "during",
    "every",
    "all",
    "makes",
    "make"
}


CONTRADICTION_TERMS = {
    "false",
    "falsely",
    "disproven",
    "disproved",
    "debunked",
    "incorrect",
    "untrue",
    "myth",
    "not true",
    "scientifically disproven",
    "contrary to",
    "contradicts",
    "contradicted",
    "cannot be",
    "does not support"
}


SUPPORT_TERMS = {
    "confirmed",
    "verified",
    "evidence shows",
    "research shows",
    "scientific evidence",
    "demonstrates",
    "established",
    "proven",
    "proved"
}


NEGATION_TERMS = {
    "does not",
    "doesn't",
    "do not",
    "don't",
    "did not",
    "didn't",
    "not",
    "never",
    "cannot",
    "can't",
    "no"
}


UNIVERSAL_TERMS = {
    "everyone",
    "all",
    "always",
    "never",
    "everybody",
    "no one",
    "nobody"
}


QUANTITY_TERMS = {
    "exactly",
    "only",
    "minimum",
    "maximum",
    "at least",
    "at most"
}


def tokenize(text: str) -> set[str]:
    """
    Convert text into meaningful lowercase words.
    """

    words = re.findall(
        r"\b[a-zA-Z]{2,}\b",
        text.lower()
    )

    return {
        word
        for word in words
        if word not in STOP_WORDS
    }


def extract_numbers(text: str) -> set[str]:
    """
    Extract numerical values from text.
    """

    return set(
        re.findall(
            r"\d+(?:\.\d+)?",
            text
        )
    )


def split_sentences(text: str) -> list[str]:
    """
    Split evidence text into individual sentences.
    """

    if not text:
        return []

    sentences = re.split(
        r"(?<=[.!?])\s+",
        text.strip()
    )

    return [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ]


def contains_any_term(
    text: str,
    terms: set[str]
) -> bool:
    """
    Check whether any supplied term exists in text.
    """

    text_lower = text.lower()

    return any(
        term in text_lower
        for term in terms
    )



def calculate_overlap(
    claim: str,
    sentence: str
) -> float:
    """
    Calculate meaningful word overlap between
    the claim and evidence sentence.

    Normalize equivalent astronomical expressions
    before calculating word overlap.
    """

    claim_normalized = re.sub(
        r"\brevolves?\s+around\b|\borbits?\b|\borbit\b",
        "orbitrelation",
        claim.lower()
    )

    sentence_normalized = re.sub(
        r"\brevolves?\s+around\b|\borbits?\b|\borbit\b",
        "orbitrelation",
        sentence.lower()
    )

    claim_words = tokenize(claim_normalized)
    sentence_words = tokenize(sentence_normalized)

    if not claim_words:
        return 0.0

    matches = claim_words.intersection(
        sentence_words
    )

    return len(matches) / len(claim_words)



def has_equivalent_condition(
    claim: str,
    sentence: str
) -> bool:
    """
    Detect conditions that are effectively equivalent.

    Example:
        sea level <-> 1 atm / standard pressure
    """

    claim_lower = claim.lower()
    sentence_lower = sentence.lower()

    sea_level_terms = {
        "sea level",
        "sea-level"
    }

    pressure_terms = {
        "1 atm",
        "one atm",
        "standard pressure",
        "standard atmospheric pressure",
        "standard atmosphere",
        "atmospheric pressure"
    }

    claim_has_sea_level = any(
        term in claim_lower
        for term in sea_level_terms
    )

    sentence_has_pressure = any(
        term in sentence_lower
        for term in pressure_terms
    )

    if claim_has_sea_level and sentence_has_pressure:
        return True

    claim_has_pressure = any(
        term in claim_lower
        for term in pressure_terms
    )

    sentence_has_sea_level = any(
        term in sentence_lower
        for term in sea_level_terms
    )

    if claim_has_pressure and sentence_has_sea_level:
        return True

    return False


def has_different_condition(
    claim: str,
    sentence: str
) -> bool:
    """
    Detect whether the evidence describes a clearly
    different condition from the claim.
    """

    claim_lower = claim.lower()
    sentence_lower = sentence.lower()

    if has_equivalent_condition(
        claim,
        sentence
    ):
        return False

    condition_groups = [
        {
            "sea level",
            "sea-level",
            "altitude",
            "metres",
            "meters",
            "mountain"
        },
        {
            "morning",
            "evening",
            "night",
            "afternoon"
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

    for group in condition_groups:

        claim_conditions = {
            term
            for term in group
            if term in claim_lower
        }

        sentence_conditions = {
            term
            for term in group
            if term in sentence_lower
        }

        if claim_conditions:

            if not sentence_conditions:
                return True

            if not claim_conditions.intersection(
                sentence_conditions
            ):
                return True

    return False


def missing_claim_requirements(
    claim: str,
    sentence: str
) -> bool:
    """
    Check whether important requirements of the claim
    are missing from the evidence.
    """

    claim_lower = claim.lower()
    sentence_lower = sentence.lower()

    # -----------------------------------------
    # Universal claims
    # -----------------------------------------

    for term in UNIVERSAL_TERMS:

        if term in claim_lower:

            if term not in sentence_lower:
                return True

    # -----------------------------------------
    # Exact quantity claims
    # -----------------------------------------

    for term in QUANTITY_TERMS:

        if term in claim_lower:

            if term not in sentence_lower:
                return True

    # -----------------------------------------
    # Numerical requirements
    # -----------------------------------------

    claim_numbers = extract_numbers(
        claim
    )

    sentence_numbers = extract_numbers(
        sentence
    )

    if claim_numbers:

        if not claim_numbers.intersection(
            sentence_numbers
        ):
            return True

    return False


def is_direct_negation(
    claim: str,
    sentence: str
) -> bool:
    """
    Detect whether the evidence explicitly negates
    the same proposition made by the claim.
    """

    sentence_lower = sentence.lower()

    if not contains_any_term(
        sentence_lower,
        NEGATION_TERMS
    ):
        return False

    claim_words = tokenize(
        claim
    )

    sentence_words = tokenize(
        sentence
    )

    if not claim_words:
        return False

    common_words = claim_words.intersection(
        sentence_words
    )

    overlap = len(common_words) / len(
        claim_words
    )

    return overlap >= 0.60


def classify_sentence(
    claim: str,
    sentence: str
) -> str:
    """
    Classify one evidence sentence.

    Returns:

        SUPPORT
        CONTRADICT
        IRRELEVANT
    """

    if not claim.strip():
        return "IRRELEVANT"

    if not sentence.strip():
        return "IRRELEVANT"

    sentence_lower = sentence.lower()

    overlap = calculate_overlap(
        claim,
        sentence
    )

    # -----------------------------------------
    # Very weak relationship
    # -----------------------------------------

    if overlap < 0.25:
        return "IRRELEVANT"

    # -----------------------------------------
    # Direct negation has highest priority.
    # -----------------------------------------

    if is_direct_negation(
        claim,
        sentence
    ):
        return "CONTRADICT"

    # -----------------------------------------
    # Explicit contradiction.
    #
    # This must happen BEFORE support detection.
    # -----------------------------------------

    if contains_any_term(
        sentence_lower,
        CONTRADICTION_TERMS
    ):

        if overlap >= 0.30:
            return "CONTRADICT"

    # -----------------------------------------
    # Different conditions are not contradictions.
    # -----------------------------------------

    if has_different_condition(
        claim,
        sentence
    ):
        return "IRRELEVANT"

    # -----------------------------------------
    # Important claim requirements must exist
    # before evidence can support the claim.
    # -----------------------------------------

    if missing_claim_requirements(
        claim,
        sentence
    ):
        return "IRRELEVANT"

    # -----------------------------------------
    # Numerical claims.
    # -----------------------------------------

    claim_numbers = extract_numbers(
        claim
    )

    sentence_numbers = extract_numbers(
        sentence
    )

    if claim_numbers:

        if claim_numbers.intersection(
            sentence_numbers
        ):

            if overlap >= 0.40:
                return "SUPPORT"

        return "IRRELEVANT"

    # -----------------------------------------
    # Explicit support.
    # -----------------------------------------

    if contains_any_term(
        sentence_lower,
        SUPPORT_TERMS
    ):

        if overlap >= 0.40:
            return "SUPPORT"

    # -----------------------------------------
    # Strong direct overlap.
    #
    # This is deliberately conservative.
    # -----------------------------------------

    if overlap >= 0.75:
        return "SUPPORT"

    return "IRRELEVANT"


def classify_evidence(
    claim: str,
    evidence: Evidence
) -> dict:
    """
    Classify an evidence item sentence by sentence.

    Important:
    If an evidence item contains BOTH support and
    contradiction, it is treated as AMBIGUOUS and
    cannot independently determine the final verdict.
    """

    sentences = split_sentences(
        evidence.content
    )

    classified = []

    for sentence in sentences:

        label = classify_sentence(
            claim,
            sentence
        )

        classified.append(
            {
                "sentence": sentence,
                "label": label
            }
        )

    support_sentences = [
        item["sentence"]
        for item in classified
        if item["label"] == "SUPPORT"
    ]

    contradict_sentences = [
        item["sentence"]
        for item in classified
        if item["label"] == "CONTRADICT"
    ]

    # -----------------------------------------
    # Both directions present.
    # Treat as ambiguous.
    # -----------------------------------------

    if support_sentences and contradict_sentences:

        classification = "AMBIGUOUS"

    elif support_sentences:

        classification = "SUPPORT"

    elif contradict_sentences:

        classification = "CONTRADICT"

    else:

        classification = "IRRELEVANT"

    return {
        "evidence": evidence,
        "support": support_sentences,
        "contradict": contradict_sentences,
        "classification": classification
    }


def classify_all_evidence(
    claim: str,
    evidence: list[Evidence]
) -> list[dict]:
    """
    Classify every evidence item.
    """

    results = []

    for item in evidence:

        results.append(
            classify_evidence(
                claim,
                item
            )
        )

    return results


def get_decisive_evidence(
    claim: str,
    evidence: list[Evidence]
) -> dict:
    """
    Separate evidence into support, contradiction,
    ambiguous and irrelevant groups.
    """

    results = classify_all_evidence(
        claim,
        evidence
    )

    support = []
    contradict = []
    ambiguous = []
    irrelevant = []

    for result in results:

        classification = result[
            "classification"
        ]

        if classification == "SUPPORT":

            support.append(result)

        elif classification == "CONTRADICT":

            contradict.append(result)

        elif classification == "AMBIGUOUS":

            ambiguous.append(result)

        else:

            irrelevant.append(result)

    return {
        "support": support,
        "contradict": contradict,
        "ambiguous": ambiguous,
        "irrelevant": irrelevant
    }