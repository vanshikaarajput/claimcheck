from evidence import Evidence


VERIFIED = "VERIFIED"
CONTRADICTED = "CONTRADICTED"
INSUFFICIENT = "INSUFFICIENT EVIDENCE"


def analyze_evidence(
    claim: str,
    evidence: list[Evidence]
) -> str:

    if not evidence:
        return INSUFFICIENT

    combined_text = " ".join(
        item.content.lower()
        for item in evidence
    )

    claim_lower = claim.lower()

    # Basic contradiction indicators
    contradiction_terms = [
        "disproven",
        "false",
        "myth",
        "not based",
        "scientifically disproven",
        "incorrect",
        "debunked"
    ]

    # Basic support indicators
    support_terms = [
        "confirmed",
        "verified",
        "scientific evidence",
        "evidence shows",
        "research shows"
    ]

    contradiction_score = sum(
        1 for term in contradiction_terms
        if term in combined_text
    )

    support_score = sum(
        1 for term in support_terms
        if term in combined_text
    )

    if contradiction_score > support_score:
        return CONTRADICTED

    if support_score > contradiction_score:
        return VERIFIED

    return INSUFFICIENT
    