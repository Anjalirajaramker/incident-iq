from functools import lru_cache

from fastapi import APIRouter, HTTPException
from app.traces import get_trace
from app.logs import get_logs_by_trace
from ml.live_gru_rca import (
    LiveGruRcaAnalyzer,
    ModelArtifactsUnavailable,
    PrometheusUnavailable,
)

router = APIRouter()


@lru_cache(maxsize=1)
def _live_gru_analyzer():
    return LiveGruRcaAnalyzer()


@router.get("/incidents/live/analyze")
async def analyze_live_incident():
    try:
        return await _live_gru_analyzer().analyze()
    except ModelArtifactsUnavailable as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc),
        ) from exc
    except PrometheusUnavailable as exc:
        raise HTTPException(
            status_code=502,
            detail=str(exc),
        ) from exc


@router.get("/incidents/{trace_id}/telemetry")
async def get_incident_telemetry(trace_id: str):
    trace_data = get_trace(trace_id)
    logs_data = await get_logs_by_trace(trace_id, size=100)

    return {
        "incident_id": trace_id,
        "trace": trace_data,
        "logs": logs_data
    }
