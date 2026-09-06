import asyncio

from fastapi import FastAPI

from schemas import ClaimRequest, ClaimResponse
from retrieval import search_wikipedia
from news import search_news
from verification import analyze_evidence


app = FastAPI()


@app.get("/")
async def root():
    return {"status": "healthy"}


@app.post("/verify", response_model=ClaimResponse)
async def verify_claim(request: ClaimRequest):

    # Start both evidence retrieval tasks in parallel
    wikipedia_task = search_wikipedia(request.claim)
    news_task = search_news(request.claim)

    wikipedia_evidence, news_evidence = await asyncio.gather(
        wikipedia_task,
        news_task
    )

    # Combine evidence from all sources
    all_evidence = wikipedia_evidence + news_evidence

    # Analyze the collected evidence
    verdict = analyze_evidence(
        request.claim,
        all_evidence
    )

    return ClaimResponse(
        claim=request.claim,
        evidence=all_evidence,
        verdict=verdict
    )