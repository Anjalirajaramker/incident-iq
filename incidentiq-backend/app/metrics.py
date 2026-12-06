import httpx
from fastapi import APIRouter, HTTPException

router = APIRouter()

PROMETHEUS_URL = "http://localhost:9090"

queries = {
    "request_rate": """
        sum by (service_name) (
            rate(http_server_request_duration_seconds_count[5m])
        )
    """,

   "error_rate": """
    sum by (service_name) (
        rate(http_server_request_duration_seconds_count{
            http_response_status_code=~"4..|5.."
        }[5m])
    )
""",

    "p50_latency": """
        histogram_quantile(
            0.50,
            sum by (le, service_name) (
                rate(http_server_request_duration_seconds_bucket[5m])
            )
        )
    """,

    "p95_latency": """
        histogram_quantile(
            0.95,
            sum by (le, service_name) (
                rate(http_server_request_duration_seconds_bucket[5m])
            )
        )
    """,

    "p99_latency": """
        histogram_quantile(
            0.99,
            sum by (le, service_name) (
                rate(http_server_request_duration_seconds_bucket[5m])
            )
        )
    """,
    "cpu_utilization": """
    max by (container_name) (
        container_cpu_utilization_ratio
    )
""",

"memory_usage_bytes": """
    max by (container_name) (
        container_memory_usage_total_bytes
    )
""",

"memory_utilization": """
    max by (container_name) (
        container_memory_percent_ratio
    )
"""
}

@router.get("/metrics")
async def get_metrics():
    results = {}

    try:
        async with httpx.AsyncClient(timeout=15) as client:
            for name, query in queries.items():
                response = await client.get(
                    f"{PROMETHEUS_URL}/api/v1/query",
                    params={"query": query}
                )
                response.raise_for_status()

                data = response.json()

                if data["status"] != "success":
                    raise HTTPException(
                        status_code=502,
                        detail=f"Prometheus query failed: {name}"
                    )

                results[name] = data["data"]["result"]

        return {
            "source": "prometheus",
            "metrics": results
        }

    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Prometheus connection failed: {exc}"
        )