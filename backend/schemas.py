from pydantic import BaseModel
from typing import List

from evidence import Evidence


class ClaimRequest(BaseModel):
    claim: str


class ClaimResponse(BaseModel):
    claim: str
    evidence: List[Evidence]
    verdict: str