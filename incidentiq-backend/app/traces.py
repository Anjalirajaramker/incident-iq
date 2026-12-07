import json
from urllib.request import urlopen
from urllib.error import HTTPError, URLError

from fastapi import APIRouter, HTTPException

router = APIRouter()

JAEGER_URL = "http://localhost:59178/jaeger/ui/api/v3"


@router.get("/traces/{trace_id}")
def get_trace(trace_id: str):
    url = f"{JAEGER_URL}/traces/{trace_id}"

    try:
        with urlopen(url, timeout=15) as response:
            data = json.loads(response.read().decode("utf-8"))

    except HTTPError as e:
        raise HTTPException(
            status_code=e.code,
            detail="Jaeger returned an error while fetching the trace"
        )

    except URLError:
        raise HTTPException(
            status_code=503,
            detail="Unable to connect to Jaeger"
        )

    except (TimeoutError, ValueError):
        raise HTTPException(
            status_code=502,
            detail="Invalid or timed-out Jaeger response"
        )

    result = data.get("result", {})
    resource_spans = result.get("resourceSpans", [])

    spans = []

    for resource_span in resource_spans:
        attributes = resource_span.get("resource", {}).get("attributes", [])

        service_name = next(
            (
                attr["value"].get("stringValue")
                for attr in attributes
                if attr.get("key") == "service.name"
            ),
            "unknown"
        )

        for scope_span in resource_span.get("scopeSpans", []):
            for span in scope_span.get("spans", []):
                spans.append({
                    "service_name": service_name,
                    "trace_id": span.get("traceId"),
                    "span_id": span.get("spanId"),
                    "parent_span_id": span.get("parentSpanId"),
                    "operation_name": span.get("name"),
                    "start_time": span.get("startTimeUnixNano"),
                    "end_time": span.get("endTimeUnixNano"),
                    "kind": span.get("kind"),
                    "status": span.get("status"),
                    "attributes": span.get("attributes", []),
                    "events": span.get("events", [])
                })

    return {
        "trace_id": trace_id,
        "span_count": len(spans),
        "spans": spans
    }
