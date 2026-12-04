import asyncio
import os

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from schemas import ClaimRequest, ClaimResponse
from retrieval import search_wikipedia, WikipediaUnavailableError
from news import search_news
from evidence_ranker import rank_evidence
from evidence_llm_evaluator import (
    evaluate_sentence_with_llm,
    is_sentence_relevant,
)
from text_utils import (
    clean_claim_text,
    content_terms,
    jaccard,
    split_sentences,
)


app = FastAPI(
    title="ClaimCheck",
    description="Evidence-based AI fact checking system",
    version="1.1.0",
)


# ============================================================
# SETTINGS
# ============================================================

# Maximum number of evidence sentences sent to Ollama for one claim.
MAX_LLM_SENTENCES = 8

MAX_SENTENCES_PER_ITEM = 25

# A non-Wikipedia item shorter than this is treated as a bare headline.
HEADLINE_MAX_CHARS = 250

STRENGTH_RANK = {
    "DIRECT": 2,
    "STRONG": 1,
}

DECISIVE_STRENGTHS = {
    "DIRECT",
    "STRONG",
}


# ============================================================
# CORS
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    os.getenv("FRONTEND_URL", ""),
],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# ROOT
# ============================================================

@app.get("/")
async def root():
    return {
        "status": "healthy",
        "service": "ClaimCheck",
    }


# ============================================================
# EVIDENCE HELPERS
# ============================================================

def source_family(evidence) -> str:
    """
    The underlying source of an evidence item.

    Every Wikipedia article belongs to the same family: articles cite and
    copy each other, so they are not independent corroboration.
    """

    return (evidence.source or "").strip().lower() or "unknown"


def is_headline_only(evidence) -> bool:
    """
    A news headline (or a snippet that only repeats its title) is not
    factual evidence on its own.
    """

    if source_family(evidence) == "wikipedia":
        return False

    content = (evidence.content or "").strip()
    title = (evidence.title or "").strip()

    if len(content) < HEADLINE_MAX_CHARS:
        return True

    return jaccard(content_terms(title), content_terms(content)) >= 0.6


# ============================================================
# EVIDENCE EVALUATION
# ============================================================

def evaluate_evidence(
    claim: str,
    evidence: list,
    max_llm_calls: int = MAX_LLM_SENTENCES,
) -> dict:
    """
    Classify every evidence sentence and group the evidence items.

    Returns:
        support / contradict: items with at least one DIRECT or STRONG
            sentence for that side (an item can appear in both lists)
        irrelevant: everything else, each with a ``relevant`` flag
        diagnostics: counters used to explain the verdict
    """

    support = []
    contradict = []
    irrelevant = []

    diagnostics = {
        "retrieved": len(evidence),
        "headline_only": 0,
        "assessment_failures": 0,
        "set_aside_historical": 0,
        "set_aside_conditions": 0,
        "llm_calls": 0,
    }

    llm_calls = 0

    for item in evidence:

        if is_headline_only(item):

            diagnostics["headline_only"] += 1

            irrelevant.append({
                "evidence": item,
                "relevant": is_sentence_relevant(claim, item.title or ""),
            })

            continue

        item_support = []
        item_contradict = []
        item_relevant = False

        sentences = split_sentences(item.content)[:MAX_SENTENCES_PER_ITEM]

        for sentence in sentences:

            result = evaluate_sentence_with_llm(
                claim,
                sentence,
                allow_llm=llm_calls < max_llm_calls,
            )

            if result["method"] == "llm":
                llm_calls += 1

            if result["method"] == "fallback":
                diagnostics["assessment_failures"] += 1

            if result["tag"] == "historical":
                diagnostics["set_aside_historical"] += 1

            if result["tag"] == "condition_mismatch":
                diagnostics["set_aside_conditions"] += 1

            if (
                result["tag"] != "mention"
                and is_sentence_relevant(claim, sentence)
            ):
                item_relevant = True

            if result["strength"] not in DECISIVE_STRENGTHS:
                continue

            entry = {
                "sentence": sentence,
                "strength": result["strength"],
                "reason": result["reason"],
                "method": result["method"],
            }

            if result["classification"] == "SUPPORT":
                item_support.append(entry)

            elif result["classification"] == "CONTRADICT":
                item_contradict.append(entry)

        if item_support:
            support.append({
                "evidence": item,
                "support": item_support,
            })

        if item_contradict:
            contradict.append({
                "evidence": item,
                "contradict": item_contradict,
            })

        if not item_support and not item_contradict:
            irrelevant.append({
                "evidence": item,
                "relevant": item_relevant,
            })

    diagnostics["llm_calls"] = llm_calls

    return {
        "support": support,
        "contradict": contradict,
        "irrelevant": irrelevant,
        "diagnostics": diagnostics,
    }


# ============================================================
# DECISIVE STATEMENTS AND SOURCE INDEPENDENCE
# ============================================================

def collect_units(entries: list, key: str) -> list[dict]:
    """Flatten evidence entries into one record per decisive sentence."""

    units = []

    for entry in entries:
        evidence = entry.get("evidence")

        if evidence is None:
            continue

        for sentence in entry.get(key, []):
            units.append({
                "family": source_family(evidence),
                "title": (evidence.title or "").strip(),
                "sentence": sentence["sentence"],
                "strength": sentence["strength"],
                "reason": sentence["reason"],
                "method": sentence.get("method", "rule"),
            })

    return units


def dedupe_units(units: list[dict]) -> list[dict]:
    """
    Collapse repeated statements into one.

    Two sentences from the same source family that say nearly the same thing,
    or the same sentence copied across sources, are ONE statement, not
    independent corroboration.
    """

    ordered = sorted(
        units,
        key=lambda unit: (
            -STRENGTH_RANK.get(unit["strength"], 0),
            0 if unit["method"] == "rule" else 1,
        ),
    )

    kept: list[dict] = []

    for unit in ordered:

        terms = content_terms(unit["sentence"])

        duplicate = False

        for other in kept:

            limit = 0.8 if other["family"] == unit["family"] else 0.95

            if jaccard(terms, other["terms"]) >= limit:
                duplicate = True
                break

        if not duplicate:
            kept.append({**unit, "terms": terms})

    return kept


def count_independent_sources(decisive_evidence: list) -> int:
    """Number of distinct source families behind the decisive statements."""

    units = []

    for key in ("support", "contradict"):
        units.extend(collect_units(decisive_evidence, key))

    return len({unit["family"] for unit in dedupe_units(units)})


def is_sufficient(units: list[dict]) -> bool:
    """
    Is a set of decisive statements strong enough to carry a verdict?

    Needs at least one rule-based DIRECT/STRONG statement, or at least two
    distinct LLM-judged statements. A single LLM judgement never decides.
    """

    if any(
        unit["method"] == "rule"
        and unit["strength"] in DECISIVE_STRENGTHS
        for unit in units
    ):
        return True

    return sum(
        1 for unit in units
        if unit["method"] == "llm"
    ) >= 2

# ============================================================
# CONFIDENCE
# ============================================================

def calculate_confidence(decisive_evidence: list) -> int:
    """
    Confidence from the strength and independence of the decisive
    statements - never from how many articles were retrieved.
    """

    units = []

    for key in ("support", "contradict"):
        units.extend(collect_units(decisive_evidence, key))

    units = dedupe_units(units)

    if not units:
        return 0

    rule_units = [unit for unit in units if unit["method"] == "rule"]

    if any(unit["strength"] == "DIRECT" for unit in rule_units):
        base = 80
    elif rule_units:
        base = 68
    else:
        base = 55

    independent = len({unit["family"] for unit in units})

    bonus = min(10, 5 * (independent - 1))

    return min(90, base + bonus)


# ============================================================
# FINAL VERDICT
# ============================================================

def determine_verdict(
    evaluation: dict
) -> tuple[str, int, list]:
    """
    Turn classified evidence into (verdict, confidence, decisive evidence).

    VERIFIED / CONTRADICTED need sufficient, unopposed evidence.
    Anything weak, ambiguous, irrelevant or in unresolved conflict is
    INSUFFICIENT EVIDENCE with confidence 0.
    """

    support = evaluation.get("support", [])
    contradict = evaluation.get("contradict", [])

    support_units = dedupe_units(collect_units(support, "support"))
    contradict_units = dedupe_units(collect_units(contradict, "contradict"))

    support_ok = is_sufficient(support_units)
    contradict_ok = is_sufficient(contradict_units)

    if support_ok and contradict_ok:
        return ("INSUFFICIENT EVIDENCE", 0, [])

    if support_ok:

        confidence = calculate_confidence(support)

        if contradict_units:
            confidence = min(confidence, 70)

        return ("VERIFIED", confidence, support)

    if contradict_ok:

        confidence = calculate_confidence(contradict)

        if support_units:
            confidence = min(confidence, 70)

        return ("CONTRADICTED", confidence, contradict)

    return ("INSUFFICIENT EVIDENCE", 0, [])


# ============================================================
# SOURCES AND RESPONSE EVIDENCE
# ============================================================

def build_supporting_sources(
    decisive_evidence: list
) -> list[str]:

    sources = []

    for item in decisive_evidence:

        evidence = item.get("evidence")

        if evidence is None:
            continue

        title = (evidence.title or "").strip()

        if title and title not in sources:
            sources.append(title)

    return sources


def select_response_evidence(
    ranked_evidence: list,
    evaluation: dict,
    decisive_evidence: list,
) -> list:
    """
    Evidence returned to the frontend: decisive items first, then other
    items that are really about the claim. Unrelated pages and headlines
    are left out.
    """

    selected = []
    seen = set()

    def _add(evidence) -> None:
        if id(evidence) not in seen:
            seen.add(id(evidence))
            selected.append(evidence)

    for entry in decisive_evidence:
        _add(entry["evidence"])

    for key in ("support", "contradict"):
        for entry in evaluation.get(key, []):
            _add(entry["evidence"])

    for entry in evaluation.get("irrelevant", []):
        if entry.get("relevant"):
            _add(entry["evidence"])

    # Keep the ranker's order inside each group.
    order = {id(item): index for index, item in enumerate(ranked_evidence)}

    decisive_count = len(
        {id(entry["evidence"]) for entry in decisive_evidence}
    )

    head = sorted(selected[:decisive_count], key=lambda e: order.get(id(e), 0))
    tail = sorted(selected[decisive_count:], key=lambda e: order.get(id(e), 0))

    return head + tail


# ============================================================
# REASONING (built from the evidence itself, never invented)
# ============================================================

def _shorten(text: str, limit: int = 320) -> str:
    text = " ".join(text.split())

    if len(text) <= limit:
        return text

    return text[: limit - 1].rstrip() + "\u2026"


def _describe_unit(unit: dict) -> str:
    return (
        f'{unit["title"] or "A source"} states: '
        f'"{_shorten(unit["sentence"])}" - {unit["reason"]}'
    )


def build_reasoning(
    verdict: str,
    evaluation: dict,
    decisive_evidence: list,
    notes: list[str],
) -> str:
    """Explain the verdict using the strongest relevant evidence."""

    diagnostics = evaluation.get("diagnostics", {})
    parts: list[str] = []

    if verdict in {"VERIFIED", "CONTRADICTED"}:

        key = "support" if verdict == "VERIFIED" else "contradict"

        units = dedupe_units(collect_units(decisive_evidence, key))

        parts.append(
            "The evidence supports the claim."
            if verdict == "VERIFIED"
            else "The evidence contradicts the claim."
        )

        for unit in units[:2]:
            parts.append(_describe_unit(unit))

        families = sorted({unit["family"] for unit in units})

        if len(families) == 1:
            parts.append(
                f"This rests on a single source family ({families[0]}); "
                "there is no independent corroboration."
            )
        else:
            parts.append(
                "Independent source families agree: "
                + ", ".join(families)
                + "."
            )

        if all(unit["strength"] == "STRONG" for unit in units):
            parts.append(
                "The source does not state every condition of the claim, "
                "so this is not treated as direct evidence."
            )

    else:

        support_units = dedupe_units(
            collect_units(evaluation.get("support", []), "support")
        )

        contradict_units = dedupe_units(
            collect_units(evaluation.get("contradict", []), "contradict")
        )

        if is_sufficient(support_units) and is_sufficient(contradict_units):

            parts.append(
                "Insufficient evidence: reliable-looking evidence points "
                "in both directions and the conflict cannot be resolved."
            )
            parts.append("Supporting: " + _describe_unit(support_units[0]))
            parts.append("Contradicting: " + _describe_unit(contradict_units[0]))

        elif support_units or contradict_units:

            parts.append(
                "Insufficient evidence: the only relevant statements came "
                "from a single semantic (LLM) judgement, which is not "
                "enough to decide."
            )

        elif diagnostics.get("retrieved", 0) == 0:

            parts.append(
                "Insufficient evidence: no sources returned any material "
                "for this claim."
            )

        else:

            parts.append(
                "Insufficient evidence: "
                f'{diagnostics.get("retrieved", 0)} source(s) were '
                "retrieved, but none contained a statement that clearly "
                "supports or contradicts the claim under the same "
                "conditions."
            )

    if diagnostics.get("set_aside_historical"):
        parts.append(
            f'{diagnostics["set_aside_historical"]} statement(s) describing '
            "historical or superseded situations were set aside."
        )

    if diagnostics.get("set_aside_conditions"):
        parts.append(
            f'{diagnostics["set_aside_conditions"]} statement(s) about '
            "different conditions (such as altitude or pressure) were "
            "set aside."
        )

    if diagnostics.get("headline_only"):
        parts.append(
            f'{diagnostics["headline_only"]} news headline(s) were not '
            "counted because a headline alone is not factual evidence."
        )

    if diagnostics.get("assessment_failures"):
        parts.append(
            f'{diagnostics["assessment_failures"]} sentence(s) could not '
            "be assessed because the local language model (Ollama) was "
            "unavailable or returned an unusable answer."
        )

    parts.extend(notes)

    return " ".join(parts)


# ============================================================
# VERIFY CLAIM
# ============================================================

@app.post(
    "/verify",
    response_model=ClaimResponse
)
async def verify_claim(
    request: ClaimRequest
):

    claim = clean_claim_text(request.claim)

    if not claim:

        return ClaimResponse(
            claim=claim,
            evidence=[],
            verdict="INSUFFICIENT EVIDENCE",
            confidence=0,
            reasoning=(
                "No claim was provided "
                "for verification."
            ),
            supporting_sources=[],
        )

    # --------------------------------------------------------
    # RETRIEVE EVIDENCE
    # --------------------------------------------------------

    wikipedia_result, news_result = await asyncio.gather(
        search_wikipedia(claim, raise_on_error=True),
        search_news(claim),
        return_exceptions=True,
    )

    notes: list[str] = []

    wikipedia_evidence = []
    news_evidence = []

    wikipedia_failed = isinstance(wikipedia_result, BaseException)

    if wikipedia_failed:
        notes.append("Wikipedia could not be reached.")
    else:
        wikipedia_evidence = list(wikipedia_result or [])

    if isinstance(news_result, BaseException):
        notes.append("The news source could not be reached.")
    else:
        news_evidence = list(news_result or [])

    all_evidence = wikipedia_evidence + news_evidence

    if wikipedia_failed and not all_evidence:

        raise HTTPException(
            status_code=503,
            detail=(
                "Evidence sources are currently unreachable "
                "(Wikipedia could not be contacted). "
                "Check your internet connection and try again."
            ),
        )

    # --------------------------------------------------------
    # RANK EVIDENCE
    # --------------------------------------------------------

    ranked_evidence = rank_evidence(
        claim,
        all_evidence,
    )

    # --------------------------------------------------------
    # EVALUATE EVIDENCE (blocking HTTP calls -> worker thread)
    # --------------------------------------------------------

    evaluation = await asyncio.to_thread(
        evaluate_evidence,
        claim,
        ranked_evidence,
    )

    # --------------------------------------------------------
    # DETERMINE VERDICT
    # --------------------------------------------------------

    (
        verdict,
        confidence,
        decisive_evidence,
    ) = determine_verdict(
        evaluation
    )

    # --------------------------------------------------------
    # EXPLANATION, SOURCES, RESPONSE
    # --------------------------------------------------------

    reasoning = build_reasoning(
        verdict,
        evaluation,
        decisive_evidence,
        notes,
    )

    return ClaimResponse(
        claim=claim,
        evidence=select_response_evidence(
            ranked_evidence,
            evaluation,
            decisive_evidence,
        ),
        verdict=verdict,
        confidence=confidence,
        reasoning=reasoning,
        supporting_sources=build_supporting_sources(
            decisive_evidence
        ),
    )
