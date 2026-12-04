
import re

from evidence import Evidence


STOP_WORDS = {
    "the", "is", "a", "an", "at", "to", "of", "and",
    "in", "on", "for", "that", "this", "under", "with",
    "from", "be", "are", "was", "were", "as", "by",
    "it", "its", "which", "their", "they", "them"
}


def tokenize(text: str) -> set[str]:
    words = re.findall(r"\b[a-zA-Z]{2,}\b", (text or "").lower())
    return {word for word in words if word not in STOP_WORDS}


def split_sentences(text: str) -> list[str]:
    return [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", text or "")
        if sentence.strip()
    ]


def calculate_relevance(claim: str, evidence: Evidence) -> float:
    claim_words = tokenize(claim)

    if not claim_words:
        return 0.0

    title_words = tokenize(evidence.title or "")
    title_matches = claim_words.intersection(title_words)

    title_score = len(title_matches) * 1.5
    best_sentence_score = 0.0

    for sentence in split_sentences(evidence.content):
        sentence_words = tokenize(sentence)
        matches = claim_words.intersection(sentence_words)

        score = len(matches) * 3.0

        if len(matches) >= 3:
            score += 5.0

        if len(matches) >= 2:
            score += 2.0

        best_sentence_score = max(best_sentence_score, score)

    return round(title_score + best_sentence_score, 2)


def extract_relevant_sentences(
    claim: str,
    evidence: Evidence,
    max_sentences: int = 5
) -> str:
    claim_words = tokenize(claim)
    scored_sentences = []

    for sentence in split_sentences(evidence.content):
        sentence_words = tokenize(sentence)
        matches = claim_words.intersection(sentence_words)

        score = len(matches) * 3.0

        if len(matches) >= 3:
            score += 5.0

        if len(matches) >= 2:
            score += 2.0

        if score > 0:
            scored_sentences.append((score, sentence))

    scored_sentences.sort(key=lambda item: item[0], reverse=True)

    selected = [
        sentence
        for _, sentence in scored_sentences[:max_sentences]
    ]

    return " ".join(selected)


def rank_evidence(
    claim: str,
    evidence: list[Evidence],
    limit: int = 6
) -> list[Evidence]:
    scored_evidence = []

    for item in evidence:
        score = calculate_relevance(claim, item)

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

    scored_evidence.sort(key=lambda item: item[0], reverse=True)

    return [
        item
        for _, item in scored_evidence[:limit]
    ]
