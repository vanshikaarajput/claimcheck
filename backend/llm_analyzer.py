import json
import httpx

from evidence import Evidence


OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "llama3.2:3b"


def analyze_with_llm(
    claim: str,
    evidence: list[Evidence]
) -> dict:

    # Convert collected evidence into text
    evidence_text = "\n\n".join(
        [
            f"""
SOURCE: {item.source}
TITLE: {item.title}
URL: {item.url}
CONTENT: {item.content}
PUBLISHED: {item.published_date}
"""
            for item in evidence
        ]
    )

    prompt = f"""
You are ClaimCheck, an evidence-based fact-checking AI.

Your job is to evaluate the claim ONLY using the supplied evidence.

CLAIM:
{claim}

EVIDENCE:
{evidence_text}

Rules:

1. Use ONLY the supplied evidence.
2. Do not use outside knowledge.
3. Do not invent facts.
4. If the evidence clearly supports the claim, verdict must be VERIFIED.
5. If the evidence clearly contradicts the claim, verdict must be CONTRADICTED.
6. If evidence is insufficient or ambiguous, verdict must be INSUFFICIENT EVIDENCE.
7. Explain your reasoning briefly.
8. Mention the important evidence sources.

Return ONLY valid JSON.

Use exactly this format:

{{
    "verdict": "VERIFIED",
    "confidence": 0,
    "reasoning": "short explanation based only on the evidence",
    "supporting_sources": ["source title"]
}}

The verdict MUST be exactly one of:

VERIFIED
CONTRADICTED
INSUFFICIENT EVIDENCE

Confidence must be an integer from 0 to 100.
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

        output = data.get("response", "")

        result = json.loads(output)

        return {
            "verdict": result.get(
                "verdict",
                "INSUFFICIENT EVIDENCE"
            ),
            "confidence": int(
                result.get("confidence", 0)
            ),
            "reasoning": result.get(
                "reasoning",
                "No reasoning provided."
            ),
            "supporting_sources": result.get(
                "supporting_sources",
                []
            )
        }

    except Exception as error:

        print(f"Local LLM error: {error}")

        return {
            "verdict": "INSUFFICIENT EVIDENCE",
            "confidence": 0,
            "reasoning": (
                "The local AI model could not analyze "
                "the available evidence."
            ),
            "supporting_sources": []
        }