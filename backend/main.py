import asyncio

from fastapi import FastAPI

from schemas import ClaimRequest, ClaimResponse
from retrieval import search_wikipedia
from news import search_news
from llm_analyzer import analyze_with_llm


app = FastAPI()


@app.get("/")
async def root():
    return {"status": "healthy"}


@app.post("/verify", response_model=ClaimResponse)
async def verify_claim(request: ClaimRequest):

    # Retrieve evidence from multiple sources in parallel
    wikipedia_task = search_wikipedia(request.claim)
    news_task = search_news(request.claim)

    wikipedia_evidence, news_evidence = await asyncio.gather(
        wikipedia_task,
        news_task
    )

    # Combine all retrieved evidence
    all_evidence = wikipedia_evidence + news_evidence

    # Ask the LLM to analyze the evidence
    analysis = analyze_with_llm(
        request.claim,
        all_evidence
    )

    return ClaimResponse(
        claim=request.claim,
        evidence=all_evidence,
        verdict=analysis["verdict"],
        confidence=analysis["confidence"],
        reasoning=analysis["reasoning"],
        supporting_sources=analysis["supporting_sources"]
    )