import asyncio

from fastapi import FastAPI

from schemas import ClaimRequest, ClaimResponse
from retrieval import search_wikipedia
from news import search_news
from evidence_ranker import rank_evidence
from llm_analyzer import analyze_with_llm


app = FastAPI()


@app.get("/")
async def root():
    return {"status": "healthy"}


@app.post("/verify", response_model=ClaimResponse)
async def verify_claim(request: ClaimRequest):

    # Start evidence retrieval tasks in parallel
    wikipedia_task = search_wikipedia(request.claim)
    news_task = search_news(request.claim)

    wikipedia_evidence, news_evidence = await asyncio.gather(
        wikipedia_task,
        news_task
    )

    # Combine evidence from all sources
    all_evidence = wikipedia_evidence + news_evidence

    # Rank evidence based on relevance to the claim
    ranked_evidence = rank_evidence(
        request.claim,
        all_evidence
    )

    # Send only the strongest evidence to the local LLM
    analysis = analyze_with_llm(
        request.claim,
        ranked_evidence
    )

    return ClaimResponse(
        claim=request.claim,
        evidence=ranked_evidence,
        verdict=analysis["verdict"],
        confidence=analysis["confidence"],
        reasoning=analysis["reasoning"],
        supporting_sources=analysis["supporting_sources"]
    )