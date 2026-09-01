from fastapi import FastAPI
from schemas import ClaimRequest, ClaimResponse
from evidence import Evidence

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
def verify_claim(request: ClaimRequest):

    sample_evidence = Evidence(
        source="Demo Source",
        title="Demo Evidence",
        url="https://example.com",
        content="This is placeholder evidence. Real sources will be connected later.",
        published_date=None
    )

    return ClaimResponse(
        claim=request.claim,
        evidence=[sample_evidence],
        verdict="INSUFFICIENT EVIDENCE"
    )