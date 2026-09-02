from fastapi import FastAPI
from schemas import ClaimRequest, ClaimResponse
from retrieval import search_wikipedia


app = FastAPI(
    title="ClaimCheck API",
    description="AI-powered factual claim verification system",
    version="1.0.0"
)


@app.get("/")
def root():
    return {
        "message": "ClaimCheck API is running!"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy"
    }


@app.post("/verify", response_model=ClaimResponse)
async def verify_claim(request: ClaimRequest):

    evidence = await search_wikipedia(request.claim)

    return ClaimResponse(
        claim=request.claim,
        evidence=evidence,
        verdict="INSUFFICIENT EVIDENCE"
    )