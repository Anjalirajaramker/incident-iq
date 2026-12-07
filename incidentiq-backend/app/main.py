from fastapi import FastAPI
from app.incidents import router as incidents_router
from app.logs import router as logs_router
from app.metrics import router as metrics_router
from app.traces import router as traces_router
app = FastAPI(
    title="IncidentIQ API",
    description="Automated Root Cause Analysis for Microservices",
    version="0.1.0"
)

app.include_router(logs_router)
app.include_router(metrics_router)
app.include_router(traces_router)
app.include_router(incidents_router)
@app.get("/")
def home():
    return {"message": "Welcome to IncidentIQ"}

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "incidentiq-backend"
    }
