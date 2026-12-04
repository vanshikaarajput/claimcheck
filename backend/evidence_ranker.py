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
    "by"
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


def split_sentences(text: str) -> list[str]:
    """
    Split evidence text into individual sentences.
    """

    sentences = re.split(
        r"(?<=[.!?])\s+",
        text
    )

    return [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ]


def calculate_relevance(
    claim: str,
    evidence: Evidence
) -> float:
    """
    Calculate relevance using claim words,
    title matches and sentence-level matches.
    """

    claim_words = tokenize(claim)

    if not claim_words:
        return 0.0

    title_words = tokenize(
        evidence.title
    )

    title_matches = (
        claim_words.intersection(title_words)
    )

    title_score = len(title_matches) * 1.5

    sentences = split_sentences(
        evidence.content
    )

    best_sentence_score = 0.0

    for sentence in sentences:

        sentence_words = tokenize(
            sentence
        )

        matches = claim_words.intersection(
            sentence_words
        )

        score = len(matches) * 3.0

        # Strong bonus when several claim
        # concepts appear in the same sentence.
        if len(matches) >= 3:
            score += 5.0

        # Strong bonus for numeric information.
        claim_numbers = set(
            re.findall(
                r"\d+(?:\.\d+)?",
                claim
            )
        )

        sentence_numbers = set(
            re.findall(
                r"\d+(?:\.\d+)?",
                sentence
            )
        )

        if claim_numbers.intersection(
            sentence_numbers
        ):
            score += 6.0

        best_sentence_score = max(
            best_sentence_score,
            score
        )

    return round(
        title_score + best_sentence_score,
        2
    )


def extract_relevant_sentences(
    claim: str,
    evidence: Evidence,
    max_sentences: int = 3
) -> str:
    """
    Extract the strongest sentences from an evidence item.
    """

    sentences = split_sentences(
        evidence.content
    )

    claim_words = tokenize(claim)

    scored_sentences = []

    for sentence in sentences:

        sentence_words = tokenize(
            sentence
        )

        matches = claim_words.intersection(
            sentence_words
        )

        score = len(matches) * 3.0

        # Numeric overlap is highly useful
        # for scientific/factual claims.
        claim_numbers = set(
            re.findall(
                r"\d+(?:\.\d+)?",
                claim
            )
        )

        sentence_numbers = set(
            re.findall(
                r"\d+(?:\.\d+)?",
                sentence
            )
        )

        if claim_numbers.intersection(
            sentence_numbers
        ):
            score += 6.0

        if len(matches) >= 3:
            score += 5.0

        scored_sentences.append(
            (score, sentence)
        )

    scored_sentences.sort(
        key=lambda item: item[0],
        reverse=True
    )

    selected = [
        sentence
        for score, sentence
        in scored_sentences[:max_sentences]
        if score > 0
    ]

    return " ".join(selected)

def rank_evidence(
    claim: str,
    evidence: list[Evidence],
    limit: int = 6
) -> list[Evidence]:
    """
    Rank evidence and keep only relevant results.
    """

    scored_evidence = []

    for item in evidence:
        score = calculate_relevance(claim, item)

        # Remove evidence with no meaningful word overlap.
        if score <= 0:
            continue

        relevant_content = extract_relevant_sentences(
            claim,
            item
        )

        if not relevant_content:
            continue

        item.content = relevant_content
        scored_evidence.append((score, item))

    scored_evidence.sort(
        key=lambda item: item[0],
        reverse=True
    )

    return [
        item
        for score, item in scored_evidence[:limit]
    ]
