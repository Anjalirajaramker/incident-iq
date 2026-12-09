# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

import json
import hmac
import logging
import os
import signal
import threading
import time
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


FLAGD_UI_URL = os.environ.get(
    "FLAGD_UI_URL",
    "http://flagd-ui:4000",
).rstrip("/")
API_TOKEN = os.environ.get("INCIDENTIQ_FAULT_API_TOKEN", "")
MAX_BODY_BYTES = 4096
MAX_DURATION_SECONDS = 300
CPU_DURATION_OPTIONS = {5, 10, 15, 30}
PERCENT_OPTIONS = {10, 25, 50, 75, 100}

CONTROLLED_FLAGS = {
    "incidentIqShippingLatencyMs",
    "incidentIqShippingHttp500Percent",
    "incidentIqShippingUnavailablePercent",
    "incidentIqPaymentFailurePercent",
    "incidentIqAdCpuWorkers",
    "incidentIqAdCpuDurationMs",
    "incidentIqAdCpuRunId",
}

PERCENT_VARIANTS = {
    10: "10%",
    25: "25%",
    50: "50%",
    75: "75%",
    100: "100%",
}


class FaultRequestError(ValueError):
    pass


class FaultConflict(RuntimeError):
    pass


class FlagdAdminError(RuntimeError):
    pass


class FlagdAdmin:
    def __init__(self, base_url):
        self.base_url = base_url.rstrip("/")

    def _request(self, method, path, payload=None):
        body = None
        headers = {"X-IncidentIQ-Fault-Token": API_TOKEN}
        if payload is not None:
            body = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"

        request = urllib.request.Request(
            f"{self.base_url}{path}",
            data=body,
            headers=headers,
            method=method,
        )
        try:
            with urllib.request.urlopen(request, timeout=5) as response:
                return json.loads(response.read().decode("utf-8") or "{}")
        except (
            OSError,
            TimeoutError,
            urllib.error.URLError,
            json.JSONDecodeError,
        ) as exc:
            raise FlagdAdminError(f"flagd-ui {method} {path} failed: {exc}") from exc

    def set_variants(self, variants, run_id=None, clear_run_id=False):
        payload = {"variants": variants}
        if run_id is not None:
            payload["run_id"] = run_id
        if clear_run_id:
            payload["clear_run_id"] = True
        response = self._request(
            "POST",
            "/api/incidentiq/fault-flags",
            payload,
        )
        if not isinstance(response, dict) or response.get("updated") is not True:
            raise FlagdAdminError("flagd-ui did not confirm the fault flag update")

    def disable_all(self):
        self.set_variants(
            {flag_name: "off" for flag_name in CONTROLLED_FLAGS},
            clear_run_id=True,
        )


def _fault_configuration(payload):
    allowed_fields = {
        "target_service",
        "fault_type",
        "duration_seconds",
        "intensity",
        "dependency",
    }
    if not isinstance(payload, dict) or set(payload) - allowed_fields:
        raise FaultRequestError("Request must contain only documented fault fields")

    target = payload.get("target_service")
    fault_type = payload.get("fault_type")
    duration = payload.get("duration_seconds")
    intensity = payload.get("intensity")
    dependency = payload.get("dependency")
    if not isinstance(target, str) or not isinstance(fault_type, str):
        raise FaultRequestError("target_service and fault_type must be strings")
    if type(duration) is not int or not 1 <= duration <= MAX_DURATION_SECONDS:
        raise FaultRequestError("duration_seconds must be an integer from 1 to 300")
    if type(intensity) is not int:
        raise FaultRequestError("intensity must be an integer")

    if (target, fault_type) == ("shipping", "latency"):
        variants = {
            100: "100ms",
            250: "250ms",
            500: "500ms",
            1000: "1000ms",
            2500: "2500ms",
            5000: "5000ms",
        }
        if intensity not in variants:
            raise FaultRequestError(
                "shipping latency intensity must be one of 100, 250, 500, "
                "1000, 2500, or 5000 milliseconds"
            )
        if dependency is not None:
            raise FaultRequestError("dependency is only valid for dependency_failure")
        return {"incidentIqShippingLatencyMs": variants[intensity]}, None

    if (target, fault_type) in {
        ("shipping", "http_500"),
        ("shipping", "unavailable"),
        ("checkout", "dependency_failure"),
    }:
        if intensity not in PERCENT_OPTIONS:
            raise FaultRequestError(
                "intensity must be one of 10, 25, 50, 75, or 100 percent"
            )
        if fault_type == "http_500":
            if dependency is not None:
                raise FaultRequestError(
                    "dependency is only valid for dependency_failure"
                )
            flag_name = "incidentIqShippingHttp500Percent"
        elif fault_type == "unavailable":
            if dependency is not None:
                raise FaultRequestError(
                    "dependency is only valid for dependency_failure"
                )
            flag_name = "incidentIqShippingUnavailablePercent"
        else:
            if dependency != "payment":
                raise FaultRequestError(
                    "checkout dependency_failure currently supports dependency=payment"
                )
            flag_name = "incidentIqPaymentFailurePercent"
        return {flag_name: PERCENT_VARIANTS[intensity]}, None

    if (target, fault_type) == ("ad", "cpu"):
        if intensity not in {1, 2}:
            raise FaultRequestError("ad CPU intensity must be 1 or 2 workers")
        if duration not in CPU_DURATION_OPTIONS:
            raise FaultRequestError(
                "ad CPU duration_seconds must be 5, 10, 15, or 30"
            )
        if dependency is not None:
            raise FaultRequestError("dependency is only valid for dependency_failure")
        duration_variant = f"{duration}s"
        return {
            "incidentIqAdCpuWorkers": "one" if intensity == 1 else "two",
            "incidentIqAdCpuDurationMs": duration_variant,
            "incidentIqAdCpuRunId": "off",
        }, "incidentIqAdCpuRunId"

    raise FaultRequestError(
        "Supported scenarios: shipping latency/http_500/unavailable, "
        "checkout dependency_failure with dependency=payment, and ad cpu"
    )


class FaultManager:
    def __init__(self, flagd_admin):
        self.flagd_admin = flagd_admin
        self.lock = threading.RLock()
        self.active = None
        self.timer = None
        self.flagd_admin.disable_all()

    def start(self, payload):
        variants, run_id_flag = _fault_configuration(payload)
        with self.lock:
            if self.active is not None:
                raise FaultConflict("A fault is already active; stop it first")

            fault_id = uuid.uuid4().hex
            run_id = fault_id if run_id_flag else None
            if run_id_flag:
                variants[run_id_flag] = run_id
            self.flagd_admin.set_variants(
                variants,
                run_id=run_id,
            )

            duration = payload["duration_seconds"]
            deadline = time.monotonic() + duration
            self.active = {
                "fault_id": fault_id,
                "target_service": payload["target_service"],
                "fault_type": payload["fault_type"],
                "dependency": payload.get("dependency"),
                "duration_seconds": duration,
                "intensity": payload["intensity"],
                "deadline": deadline,
                "variants": variants,
                "run_id_flag": run_id_flag,
            }
            self.timer = threading.Timer(duration, self._expire, args=(fault_id,))
            self.timer.daemon = True
            self.timer.start()
            logging.info(
                "Started local fault %s for %s seconds",
                fault_id,
                duration,
            )
            return self._public_state()

    def stop(self, fault_id=None):
        with self.lock:
            if self.active is None:
                return None
            if fault_id is not None and fault_id != self.active["fault_id"]:
                raise FaultConflict("fault_id does not match the active fault")

            active = self.active
            self.flagd_admin.set_variants(
                {name: "off" for name in active["variants"]},
                clear_run_id=active["run_id_flag"] is not None,
            )
            if self.timer is not None:
                self.timer.cancel()
            self.timer = None
            self.active = None
            logging.info("Stopped local fault %s", active["fault_id"])
            return {"active": False, "fault_id": active["fault_id"]}

    def _expire(self, fault_id):
        try:
            self.stop(fault_id)
        except (FaultConflict, FlagdAdminError):
            logging.exception("Failed to restore expired local fault")
            with self.lock:
                if self.active is not None and self.active["fault_id"] == fault_id:
                    self.timer = threading.Timer(1, self._expire, args=(fault_id,))
                    self.timer.daemon = True
                    self.timer.start()

    def _public_state(self):
        if self.active is None:
            return {"active": False}
        return {
            "active": True,
            "fault_id": self.active["fault_id"],
            "target_service": self.active["target_service"],
            "fault_type": self.active["fault_type"],
            "dependency": self.active["dependency"],
            "duration_seconds": self.active["duration_seconds"],
            "intensity": self.active["intensity"],
            "remaining_seconds": max(
                0,
                round(self.active["deadline"] - time.monotonic(), 1),
            ),
        }

    def status(self):
        with self.lock:
            return self._public_state()

    def close(self):
        try:
            self.stop()
        except FlagdAdminError:
            logging.exception("Failed to restore local faults during shutdown")


class FaultRequestHandler(BaseHTTPRequestHandler):
    manager = None

    def _send_json(self, status, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _authorized(self):
        provided = self.headers.get("X-IncidentIQ-Fault-Token", "")
        return bool(API_TOKEN) and hmac.compare_digest(API_TOKEN, provided)

    def _read_json(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise FaultRequestError("Content-Length must be an integer") from exc
        if length <= 0 or length > MAX_BODY_BYTES:
            raise FaultRequestError("Request body must be between 1 and 4096 bytes")
        if self.headers.get_content_type() != "application/json":
            raise FaultRequestError("Content-Type must be application/json")
        try:
            return json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise FaultRequestError("Request body must be valid JSON") from exc

    def do_GET(self):
        if self.path == "/health":
            self._send_json(200, {"status": "ok"})
            return
        if self.path == "/v1/faults/current":
            if not self._authorized():
                self._send_json(404, {"error": "not found"})
                return
            try:
                self._send_json(200, self.manager.status())
            except FlagdAdminError as exc:
                self._send_json(502, {"error": str(exc)})
            return
        self._send_json(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/v1/faults":
            self._send_json(404, {"error": "not found"})
            return
        if not self._authorized():
            self._send_json(404, {"error": "not found"})
            return
        try:
            result = self.manager.start(self._read_json())
        except FaultRequestError as exc:
            self._send_json(400, {"error": str(exc)})
        except FaultConflict as exc:
            self._send_json(409, {"error": str(exc)})
        except FlagdAdminError as exc:
            logging.error("Unable to apply local fault: %s", exc)
            self._send_json(502, {"error": str(exc)})
        else:
            self._send_json(201, result)

    def do_DELETE(self):
        if self.path != "/v1/faults/current":
            self._send_json(404, {"error": "not found"})
            return
        if not self._authorized():
            self._send_json(404, {"error": "not found"})
            return
        try:
            payload = self._read_json()
            if not isinstance(payload, dict) or set(payload) != {"fault_id"}:
                raise FaultRequestError("Request body must contain only fault_id")
            fault_id = payload.get("fault_id")
            if not isinstance(fault_id, str):
                raise FaultRequestError("fault_id is required")
            result = self.manager.stop(fault_id)
        except FaultRequestError as exc:
            self._send_json(400, {"error": str(exc)})
        except FaultConflict as exc:
            self._send_json(409, {"error": str(exc)})
        except FlagdAdminError as exc:
            logging.error("Unable to restore local fault: %s", exc)
            self._send_json(502, {"error": str(exc)})
        else:
            self._send_json(200, result or {"active": False})

    def log_message(self, format_string, *args):
        logging.info("fault-controller: " + format_string, *args)


def _shutdown_signal(_signum, _frame):
    raise KeyboardInterrupt


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    if len(API_TOKEN) < 32:
        raise RuntimeError(
            "INCIDENTIQ_FAULT_API_TOKEN must contain at least 32 characters"
        )
    manager = FaultManager(FlagdAdmin(FLAGD_UI_URL))
    FaultRequestHandler.manager = manager
    server = ThreadingHTTPServer(("0.0.0.0", 8099), FaultRequestHandler)
    signal.signal(signal.SIGINT, _shutdown_signal)
    signal.signal(signal.SIGTERM, _shutdown_signal)
    logging.info("Local fault controller listening on port 8099")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logging.info("Stopping local fault controller")
    finally:
        server.server_close()
        manager.close()


if __name__ == "__main__":
    main()
