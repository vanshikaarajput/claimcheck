from pydantic import BaseModel

from typing import List

from evidence import Evidence


class ClaimRequest(BaseModel):

    claim: str


class AnalysisResult(BaseModel):

    verdict: str

    confidence: int

    reasoning: str

    supporting_sources: List[str]


class ClaimResponse(BaseModel):

    claim: str

    evidence: List[Evidence]

    verdict: str

    confidence: int

    reasoning: str

    supporting_sources: List[str]