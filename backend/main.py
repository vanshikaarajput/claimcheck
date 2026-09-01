from fastapi import FastAPI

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