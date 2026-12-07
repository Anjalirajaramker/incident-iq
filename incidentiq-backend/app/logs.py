import httpx
from fastapi import APIRouter, HTTPException

router = APIRouter()

OPENSEARCH_URL = "http://localhost:59186"

@router.get("/logs/shipping")
async def get_shipping_logs(size: int = 10):
    query = {
        "size": size,
        "sort": [{"@timestamp": {"order": "desc"}}],
        "query": {
            "term": {
                "resource.service.name": "shipping"
            }
        }
    }

    try:
        async with httpx.AsyncClient(timeout=10) as client:
            response = await client.post(
                f"{OPENSEARCH_URL}/otel-logs-*/_search",
                json=query
            )
            response.raise_for_status()
            data = response.json()

        return {
            "service": "shipping",
            "count": data["hits"]["total"]["value"],
            "logs": [
                hit["_source"]
                for hit in data["hits"]["hits"]
            ]
        }

    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"OpenSearch connection failed: {exc}"
        )


@router.get("/logs/trace/{trace_id}")
async def get_logs_by_trace(trace_id: str, size: int = 100):
    query = {
        "size": size,
        "sort": [{"@timestamp": {"order": "asc"}}],
        "query": {
            "term": {
                "traceId": trace_id
            }
        }
    }

    try:
        async with httpx.AsyncClient(timeout=10) as client:
            response = await client.post(
                f"{OPENSEARCH_URL}/otel-logs-*/_search",
                json=query
            )
            response.raise_for_status()
            data = response.json()

        return {
            "trace_id": trace_id,
            "count": data["hits"]["total"]["value"],
            "logs": [
                hit["_source"]
                for hit in data["hits"]["hits"]
            ]
        }

    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"OpenSearch connection failed: {exc}"
        )
