from fastapi import FastAPI
from app.logs import router as logs_router
from app.metrics import router as metrics_router

app = FastAPI(
    title="IncidentIQ API",
    description="Automated Root Cause Analysis for Microservices",
    version="0.1.0"
)

app.include_router(logs_router)
app.include_router(metrics_router)

@app.get("/")
def home():
    return {"message": "Welcome to IncidentIQ"}

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "incidentiq-backend"
    }
