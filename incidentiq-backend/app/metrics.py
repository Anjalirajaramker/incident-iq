import httpx
from fastapi import APIRouter, HTTPException

router = APIRouter()

PROMETHEUS_URL = "http://localhost:9090"


SERVICE_OTEL_NAMES = {
    "adservice": "ad",
    "cartservice": "cart",
    "checkoutservice": "checkout",
    "currencyservice": "currency",
    "productcatalogservice": "product-catalog",
}


def _request_rate_query(metric, service_name, selectors, window):
    return (
        "sum by (service_name) ("
        f"rate({metric}{{service_name=\"{service_name}\"{selectors}}}"
        f"[{window}])"
        ") * 60"
    )


def _p95_latency_query(
    metric,
    service_name,
    selectors,
    window,
    milliseconds,
):
    query = (
        "histogram_quantile(0.95, "
        "sum by (le, service_name) ("
        f"rate({metric}{{service_name=\"{service_name}\"{selectors}}}"
        f"[{window}])"
        "))"
    )
    return f"{query} / 1000" if milliseconds else query


def _freshness_query(metric, service_name, selectors):
    return (
        "max by (service_name) "
        f"(timestamp({metric}{{service_name=\"{service_name}\""
        f"{selectors}}}))"
    )


def _merge_service_queries(service_queries):
    return (
        "("
        + " or ".join(
            f"({query})" for query in service_queries.values()
        )
        + ")"
    )


SERVICE_METRIC_QUERIES = {
    "request_rate": {
        "adservice": _request_rate_query(
            "rpc_server_duration_milliseconds_count",
            SERVICE_OTEL_NAMES["adservice"],
            ',rpc_service!="grpc.health.v1.Health"',
            "5s",
        ),
        "checkoutservice": _request_rate_query(
            "rpc_server_duration_milliseconds_count",
            SERVICE_OTEL_NAMES["checkoutservice"],
            ',rpc_service!="grpc.health.v1.Health"',
            "5s",
        ),
        "productcatalogservice": _request_rate_query(
            "rpc_server_call_duration_seconds_count",
            SERVICE_OTEL_NAMES["productcatalogservice"],
            "",
            "5s",
        ),
        "cartservice": _request_rate_query(
            "traces_span_metrics_calls_total",
            SERVICE_OTEL_NAMES["cartservice"],
            ',span_kind=~"Server|SPAN_KIND_SERVER"',
            "2m",
        ),
        "currencyservice": _request_rate_query(
            "traces_span_metrics_calls_total",
            SERVICE_OTEL_NAMES["currencyservice"],
            ',span_kind=~"Server|SPAN_KIND_SERVER"',
            "2m",
        ),
    },
    "p95_latency": {
        "adservice": _p95_latency_query(
            "rpc_server_duration_milliseconds_bucket",
            SERVICE_OTEL_NAMES["adservice"],
            ',rpc_service!="grpc.health.v1.Health"',
            "5s",
            milliseconds=True,
        ),
        "checkoutservice": _p95_latency_query(
            "rpc_server_duration_milliseconds_bucket",
            SERVICE_OTEL_NAMES["checkoutservice"],
            ',rpc_service!="grpc.health.v1.Health"',
            "5s",
            milliseconds=True,
        ),
        "productcatalogservice": _p95_latency_query(
            "rpc_server_call_duration_seconds_bucket",
            SERVICE_OTEL_NAMES["productcatalogservice"],
            "",
            "5s",
            milliseconds=False,
        ),
        "cartservice": _p95_latency_query(
            "traces_span_metrics_duration_milliseconds_bucket",
            SERVICE_OTEL_NAMES["cartservice"],
            ',span_kind=~"Server|SPAN_KIND_SERVER"',
            "2m",
            milliseconds=True,
        ),
        "currencyservice": _p95_latency_query(
            "traces_span_metrics_duration_milliseconds_bucket",
            SERVICE_OTEL_NAMES["currencyservice"],
            ',span_kind=~"Server|SPAN_KIND_SERVER"',
            "2m",
            milliseconds=True,
        ),
    },
}

SERVICE_FRESHNESS_QUERIES = {
    "request_rate": {
        "adservice": _freshness_query(
            "rpc_server_duration_milliseconds_count",
            SERVICE_OTEL_NAMES["adservice"],
            ',rpc_service!="grpc.health.v1.Health"',
        ),
        "checkoutservice": _freshness_query(
            "rpc_server_duration_milliseconds_count",
            SERVICE_OTEL_NAMES["checkoutservice"],
            ',rpc_service!="grpc.health.v1.Health"',
        ),
        "productcatalogservice": _freshness_query(
            "rpc_server_call_duration_seconds_count",
            SERVICE_OTEL_NAMES["productcatalogservice"],
            "",
        ),
        "cartservice": _freshness_query(
            "traces_span_metrics_calls_total",
            SERVICE_OTEL_NAMES["cartservice"],
            ',span_kind=~"Server|SPAN_KIND_SERVER"',
        ),
        "currencyservice": _freshness_query(
            "traces_span_metrics_calls_total",
            SERVICE_OTEL_NAMES["currencyservice"],
            ',span_kind=~"Server|SPAN_KIND_SERVER"',
        ),
    },
    "p95_latency": {
        "adservice": _freshness_query(
            "rpc_server_duration_milliseconds_bucket",
            SERVICE_OTEL_NAMES["adservice"],
            ',rpc_service!="grpc.health.v1.Health"',
        ),
        "checkoutservice": _freshness_query(
            "rpc_server_duration_milliseconds_bucket",
            SERVICE_OTEL_NAMES["checkoutservice"],
            ',rpc_service!="grpc.health.v1.Health"',
        ),
        "productcatalogservice": _freshness_query(
            "rpc_server_call_duration_seconds_bucket",
            SERVICE_OTEL_NAMES["productcatalogservice"],
            "",
        ),
        "cartservice": _freshness_query(
            "traces_span_metrics_duration_milliseconds_count",
            SERVICE_OTEL_NAMES["cartservice"],
            ',span_kind=~"Server|SPAN_KIND_SERVER"',
        ),
        "currencyservice": _freshness_query(
            "traces_span_metrics_duration_milliseconds_count",
            SERVICE_OTEL_NAMES["currencyservice"],
            ',span_kind=~"Server|SPAN_KIND_SERVER"',
        ),
    },
}

LIVE_FRESHNESS_QUERIES = {
    "cpu_utilization": (
        "max by (container_name) "
        "(timestamp(container_cpu_utilization_ratio))"
    ),
    "memory_usage_bytes": (
        "max by (container_name) "
        "(timestamp(container_memory_usage_total_bytes))"
    ),
    **{
        key: _merge_service_queries(service_queries)
        for key, service_queries in SERVICE_FRESHNESS_QUERIES.items()
    },
}


queries = {
    "request_rate": _merge_service_queries(
        SERVICE_METRIC_QUERIES["request_rate"]
    ),

    "error_rate": """
    sum by (service_name) (
        rate(http_server_request_duration_seconds_count{
            http_response_status_code=~"4..|5.."
        }[5s])
    )
""",

    "p50_latency": """
        histogram_quantile(
            0.50,
            sum by (le, service_name) (
                rate(rpc_server_duration_milliseconds_bucket[5s])
            )
        ) / 1000
    """,

    "p95_latency": _merge_service_queries(
        SERVICE_METRIC_QUERIES["p95_latency"]
    ),

    "p99_latency": """
        histogram_quantile(
            0.99,
            sum by (le, service_name) (
                rate(rpc_server_duration_milliseconds_bucket[5s])
            )
        ) / 1000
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
            container_memory_usage_total_bytes
        )
    """,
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