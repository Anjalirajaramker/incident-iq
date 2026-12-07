from fastapi import APIRouter
from app.traces import get_trace
from app.logs import get_logs_by_trace

router = APIRouter()


@router.get("/incidents/{trace_id}/telemetry")
async def get_incident_telemetry(trace_id: str):
    trace_data = get_trace(trace_id)
    logs_data = await get_logs_by_trace(trace_id, size=100)

    return {
        "incident_id": trace_id,
        "trace": trace_data,
        "logs": logs_data
    }
