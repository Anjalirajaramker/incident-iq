# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

# IncidentIQ local fault controller

The controller is an opt-in development service. It is not part of the default
demo compose stack. Its host port is bound to `127.0.0.1`, and the service
changes only dedicated IncidentIQ feature flags whose default variants are off.

## Start the local demo with the controller

From the `opentelemetry-demo` project directory, start the usual services and
include the optional controller profile:

```sh
docker compose \
  -f compose.yaml \
  -f compose.observability.yaml \
  -f compose.fault-injection.yaml \
  --profile incidentiq-fault-injection \
  up --build
```

The controller listens at `http://127.0.0.1:8099`. It resets its dedicated
fault flags to `off` at startup. Only one fault can be active at a time.
Before starting Compose, set `INCIDENTIQ_FAULT_API_TOKEN` to a random value of
at least 32 characters in your untracked local `.env` file. The controller and
the flagd-ui fault-flag endpoint both require this token; do not commit it.
Export the same local value in the shell used for the `curl` requests.

## Start a fault

Send `POST /v1/faults` with JSON fields `target_service`, `fault_type`,
`duration_seconds`, and `intensity`. A successful response includes a
`fault_id`, which is required to stop that activation manually.

Supported scenarios and intensity values:

| Target | Fault type | Intensity | Maximum duration |
| --- | --- | --- | --- |
| `shipping` | `latency` | milliseconds: 100, 250, 500, 1000, 2500, or 5000 | 300 seconds |
| `shipping` | `http_500` | request percentage: 10, 25, 50, 75, or 100 | 300 seconds |
| `shipping` | `unavailable` | request percentage: 10, 25, 50, 75, or 100; returns HTTP 503 | 300 seconds |
| `checkout` | `dependency_failure` | payment request percentage: 10, 25, 50, 75, or 100; include `dependency: "payment"` | 300 seconds |
| `ad` | `cpu` | 1 or 2 bounded workers | 5, 10, 15, or 30 seconds |

Example: add one second of latency to the shipping quote endpoint for 20
seconds:

```sh
curl --fail-with-body --request POST \
  http://127.0.0.1:8099/v1/faults \
  --header 'Content-Type: application/json' \
  --header "X-IncidentIQ-Fault-Token: $INCIDENTIQ_FAULT_API_TOKEN" \
  --data '{"target_service":"shipping","fault_type":"latency","duration_seconds":20,"intensity":1000}'
```

Example: fail 25% of payment calls made during checkout for 15 seconds:

```sh
curl --fail-with-body --request POST \
  http://127.0.0.1:8099/v1/faults \
  --header 'Content-Type: application/json' \
  --header "X-IncidentIQ-Fault-Token: $INCIDENTIQ_FAULT_API_TOKEN" \
  --data '{"target_service":"checkout","fault_type":"dependency_failure","dependency":"payment","duration_seconds":15,"intensity":25}'
```

Other request bodies for `POST /v1/faults`:

```json
{"target_service":"shipping","fault_type":"http_500","duration_seconds":20,"intensity":50}
{"target_service":"shipping","fault_type":"unavailable","duration_seconds":20,"intensity":25}
{"target_service":"ad","fault_type":"cpu","duration_seconds":10,"intensity":2}
```

Use the same controller URL, content type, and token headers shown above for
each request.

Inspect the active fault with `GET /v1/faults/current`.

## Stop a fault

Faults automatically revert when their duration expires. To stop one earlier,
send the `fault_id` from the start response:

```sh
curl --fail-with-body --request DELETE \
  http://127.0.0.1:8099/v1/faults/current \
  --header 'Content-Type: application/json' \
  --header "X-IncidentIQ-Fault-Token: $INCIDENTIQ_FAULT_API_TOKEN" \
  --data '{"fault_id":"<fault_id-from-start-response>"}'
```

The controller also attempts to restore its current fault during graceful
shutdown. Shipping faults are injected in its instrumented HTTP handler.
Payment dependency failures propagate through the existing checkout-to-payment
request path, and the bounded Ad CPU scenario adds the worker count to the
active trace. The demo's existing OpenTelemetry instrumentation remains in
place for metrics, logs, and traces.
The existing Ad high-CPU flag was also bounded to one worker for at most 30
seconds; the local controller's separate fault uses the selected 1- or 2-worker
intensity and its configured duration, with the opt-in Compose CPU limit.

The live GRU must not be used to claim reliable detection until the blockers
listed in the IncidentIQ backend's live compatibility report are resolved.
Shipping and payment are not separate Stage 1 models in the current
five-service GRU schema; those scenarios may instead appear in checkout
telemetry and the existing dependency graph.
