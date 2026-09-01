from fastapi import FastAPI
from schemas import ClaimRequest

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


@app.post("/verify")
def verify_claim(request: ClaimRequest):
    return {
        "claim": request.claim,
        "message": "Claim received successfully"
    }