"""
Test setup.

Puts the backend folder on sys.path and, ONLY when a project module is not
importable, installs a minimal stand-in so the suite can run anywhere.
With your real project files present, the real modules are always used.
"""

import importlib.util
import re
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

BACKEND_DIR = Path(__file__).resolve().parents[1]

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


def _missing(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is None
    except (ImportError, ValueError):
        return True


def _install(name: str, **attributes) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__dict__.update(attributes)
    sys.modules[name] = module
    return module


if _missing("evidence"):

    @dataclass
    class Evidence:
        source: str
        title: str
        url: str
        content: str
        published_date: Optional[str] = None

    _install("evidence", Evidence=Evidence)


if _missing("cleaner"):

    def clean_text(text: str) -> str:
        text = re.sub(r"<[^>]+>", "", text or "")
        return re.sub(r"\s+", " ", text).strip()

    _install("cleaner", clean_text=clean_text)


if _missing("schemas"):

    from pydantic import BaseModel
    import evidence as _evidence_module

    class ClaimRequest(BaseModel):
        claim: str

    class ClaimResponse(BaseModel):
        claim: str
        evidence: list[_evidence_module.Evidence]
        verdict: str
        confidence: int
        reasoning: str
        supporting_sources: list[str]

    _install(
        "schemas",
        ClaimRequest=ClaimRequest,
        ClaimResponse=ClaimResponse,
    )


if _missing("news"):

    async def search_news(claim: str):
        return []

    _install("news", search_news=search_news)


if _missing("evidence_ranker"):

    def rank_evidence(claim: str, evidence: list):
        return list(evidence)

    _install("evidence_ranker", rank_evidence=rank_evidence)
