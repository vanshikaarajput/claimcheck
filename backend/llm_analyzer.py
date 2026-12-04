import json

import httpx

from evidence import Evidence


OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "llama3.2:3b"


VALID_VERDICTS = {
    "VERIFIED",
    "CONTRADICTED",
    "INSUFFICIENT EVIDENCE"
}


def build_evidence_text(
    evidence: list[Evidence]
) -> str:
    """
    Build a clear evidence block for the LLM.
    """

    blocks = []

    for index, item in enumerate(evidence):

        blocks.append(
            f"""
EVIDENCE {index + 1}

SOURCE:
{item.source}

TITLE:
{item.title}

CONTENT:
{item.content}

URL:
{item.url}

PUBLISHED:
{item.published_date}
"""
        )

    return "\n".join(blocks)


def analyze_with_llm(
    claim: str,
    evidence: list[Evidence],
    verdict: str
) -> dict:
    """
    Use the local LLM only to generate reasoning
    for a verdict already determined by the classifier.
    """

    if verdict not in VALID_VERDICTS:
        verdict = "INSUFFICIENT EVIDENCE"

    evidence_text = build_evidence_text(
        evidence
    )

    prompt = f"""
You are ClaimCheck, an evidence-based fact-checking AI.

The final verdict has already been determined by
a deterministic evidence classifier.

Your job is ONLY to explain the verdict.

CLAIM:
{claim}

FINAL VERDICT:
{verdict}

SUPPLIED EVIDENCE:
{evidence_text}

IMPORTANT RULES:

1. Use ONLY the supplied evidence.

2. Do not use outside knowledge.

3. Do not invent facts.

4. Do not change the final verdict.

5. If the verdict is VERIFIED, explain which evidence
   directly supports the claim.

6. If the verdict is CONTRADICTED, explain which evidence
   directly contradicts the claim.

7. Evidence describing a different location, time,
   population, altitude, measurement, or other condition
   must NOT be described as a contradiction.

8. If the verdict is INSUFFICIENT EVIDENCE, explain why
   the available evidence does not directly prove or
   disprove the claim.

9. Keep the reasoning concise.

Return ONLY valid JSON.

Use exactly this format:

{{
    "reasoning": "Short explanation based only on the supplied evidence."
}}
"""

    try:

        response = httpx.post(
            OLLAMA_URL,
            json={
                "model": MODEL,
                "prompt": prompt,
                "stream": False,
                "format": "json"
            },
            timeout=120.0
        )

        response.raise_for_status()

        data = response.json()

        output = data.get(
            "response",
            ""
        )

        result = json.loads(output)

        reasoning = result.get(
            "reasoning",
            ""
        )

        if not isinstance(
            reasoning,
            str
        ) or not reasoning.strip():

            reasoning = (
                "The available evidence was evaluated "
                "using the ClaimCheck evidence classifier."
            )

        return {
            "reasoning": reasoning.strip()
        }

    except Exception as error:

        print(
            f"Local LLM error: {error}"
        )

        return {
            "reasoning": (
                "The available evidence was evaluated "
                "using the ClaimCheck evidence classifier."
            )
        }