from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import time
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import httpx
import numpy as np
import torch

from app.metrics import PROMETHEUS_URL as DEFAULT_PROMETHEUS_URL
from app.metrics import LIVE_FRESHNESS_QUERIES as FRESHNESS_QUERIES
from app.metrics import queries as PROMETHEUS_QUERIES
from ml import evaluate_gru_rca as evaluator


ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts" / "live_gru_rca"
PROMETHEUS_URL = os.getenv(
    "INCIDENTIQ_PROMETHEUS_URL",
    DEFAULT_PROMETHEUS_URL,
).rstrip("/")

FEATURE_QUERY_KEYS = {
    "cpu": "cpu_utilization",
    "latency": "p95_latency",
    "load": "request_rate",
    "mem": "memory_usage_bytes",
}
FEATURE_COMPATIBILITY_SCHEMA_VERSION = 1
EXPECTED_SAMPLE_STEP_SECONDS = 1
MAX_STALENESS_SECONDS = 90.0
SAMPLE_ALIGNMENT_TOLERANCE_SECONDS = 0.1
DEFAULT_Z_THRESHOLD = 3.0
FEATURE_SUFFIXES = ("cpu", "latency", "load", "mem")
FEATURE_SEMANTIC_FIELDS = ("quantity", "unit", "aggregation", "population")
LABEL_KEYS = {
    "cpu_utilization": "container_name",
    "memory_usage_bytes": "container_name",
    "request_rate": "service_name",
    "p95_latency": "service_name",
}

SERVICE_ALIASES = {
    "adservice": ("adservice", "ad"),
    "cartservice": ("cartservice", "cart"),
    "checkoutservice": ("checkoutservice", "checkout"),
    "currencyservice": ("currencyservice", "currency"),
    "productcatalogservice": (
        "productcatalogservice",
        "productcatalog",
        "product-catalog",
        "product-catalog-service",
    ),
}
_ALIAS_TO_SERVICE = {
    alias.replace("_", "-").lower(): service
    for service, aliases in SERVICE_ALIASES.items()
    for alias in aliases
}


class ModelArtifactsUnavailable(RuntimeError):
    pass


class PrometheusUnavailable(RuntimeError):
    pass


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_service(label: str) -> Optional[str]:
    normalized = label.strip().lstrip("/").replace("_", "-").lower()
    return _ALIAS_TO_SERVICE.get(normalized)


def _feature_source(feature: str, service: str) -> str:
    prefix = f"{service}_"
    if not feature.startswith(prefix):
        raise ModelArtifactsUnavailable(
            f"Feature {feature!r} does not belong to {service!r}"
        )
    suffix = feature[len(prefix):]
    query_key = FEATURE_QUERY_KEYS.get(suffix)
    if query_key is None:
        raise ModelArtifactsUnavailable(
            f"No live Prometheus mapping exists for feature {feature!r}"
        )
    return query_key


def scale_feature_window(raw_window, model_data):
    return (
        (raw_window - model_data["scaler_mean"])
        / model_data["scaler_scale"]
    ).astype(np.float32)


def _validate_feature_compatibility(
    metadata,
    service,
    features,
    step_seconds,
):
    contract = metadata.get("feature_compatibility")
    if (
        not isinstance(contract, dict)
        or contract.get("schema_version")
        != FEATURE_COMPATIBILITY_SCHEMA_VERSION
        or contract.get("status") != "verified"
    ):
        raise ModelArtifactsUnavailable(
            f"Live inference is not ready for {service!r}: the artifact "
            "does not contain a verified training-to-Prometheus feature "
            "compatibility contract."
        )

    if (
        contract.get("service_population") != evaluator.SERVICES
        or contract.get("sample_interval_seconds")
        != EXPECTED_SAMPLE_STEP_SECONDS
        or step_seconds != EXPECTED_SAMPLE_STEP_SECONDS
    ):
        raise ModelArtifactsUnavailable(
            f"Feature population or one-second cadence is incompatible "
            f"for {service!r}."
        )

    definitions = contract.get("features")
    if not isinstance(definitions, dict) or set(definitions) != set(features):
        raise ModelArtifactsUnavailable(
            f"Feature compatibility definitions are incomplete for "
            f"{service!r}."
        )

    for feature in features:
        definition = definitions.get(feature)
        if (
            not isinstance(definition, dict)
            or definition.get("status") != "verified"
        ):
            raise ModelArtifactsUnavailable(
                f"Live inference is not ready: compatibility for "
                f"{feature!r} has not been verified."
            )
        training = definition.get("training")
        live = definition.get("live")
        if not isinstance(training, dict) or not isinstance(live, dict):
            raise ModelArtifactsUnavailable(
                f"Feature semantics are missing for {feature!r}."
            )
        query_key = _feature_source(feature, service)
        if (
            training.get("column") != feature
            or live.get("source_query_key") != query_key
            or live.get("promql") != PROMETHEUS_QUERIES.get(query_key)
        ):
            raise ModelArtifactsUnavailable(
                f"Feature compatibility contract does not match the "
                f"training column or live query for {feature!r}."
            )
        for field in FEATURE_SEMANTIC_FIELDS:
            training_value = training.get(field)
            live_value = live.get(field)
            if (
                not isinstance(training_value, str)
                or not training_value.strip()
                or not isinstance(live_value, str)
                or not live_value.strip()
                or training_value != live_value
            ):
                raise ModelArtifactsUnavailable(
                    f"Feature definition, unit, aggregation, or service "
                    f"population differs for {feature!r}."
                )


def load_model_artifacts(artifact_dir: Path = ARTIFACT_DIR):
    manifest_path = artifact_dir / "manifest.json"
    if not manifest_path.is_file():
        raise ModelArtifactsUnavailable(
            "Live GRU artifacts are not available. Export them from the "
            "offline RCAEval dataset with "
            "`python -m ml.export_live_gru_artifacts`."
        )

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ModelArtifactsUnavailable(
            f"Unable to read live GRU artifact manifest: {exc}"
        ) from exc

    if manifest.get("services") != evaluator.SERVICES:
        raise ModelArtifactsUnavailable(
            "Artifact manifest service list does not match the evaluator."
        )
    manifest_step = manifest.get("step_seconds")
    manifest_contract = manifest.get("feature_compatibility")
    if (
        not isinstance(manifest_contract, dict)
        or manifest_contract.get("schema_version")
        != FEATURE_COMPATIBILITY_SCHEMA_VERSION
        or manifest_contract.get("status") != "verified"
        or manifest_contract.get("service_population") != evaluator.SERVICES
        or manifest_contract.get("sample_interval_seconds")
        != EXPECTED_SAMPLE_STEP_SECONDS
        or manifest_step != EXPECTED_SAMPLE_STEP_SECONDS
    ):
        raise ModelArtifactsUnavailable(
            "Artifact manifest lacks a verified one-second feature contract."
        )
    query_schema_keys = sorted(set(FEATURE_QUERY_KEYS.values()))
    expected_prometheus_queries = {
        key: PROMETHEUS_QUERIES[key]
        for key in query_schema_keys
    }
    expected_freshness_queries = {
        key: FRESHNESS_QUERIES[key]
        for key in query_schema_keys
    }
    if (
        manifest.get("prometheus_queries") != expected_prometheus_queries
        or manifest.get("prometheus_freshness_queries")
        != expected_freshness_queries
    ):
        raise ModelArtifactsUnavailable(
            "Artifact manifest Prometheus query schema differs from the "
            "current live query configuration; re-export the artifacts."
        )

    models = {}
    for service in evaluator.SERVICES:
        files = manifest.get("artifacts", {}).get(service, {})
        weights_path = artifact_dir / files.get("weights", "")
        metadata_path = artifact_dir / files.get("metadata", "")
        if not weights_path.is_file() or not metadata_path.is_file():
            raise ModelArtifactsUnavailable(
                f"Missing model or metadata for service {service!r}."
            )
        if (
            _sha256_file(weights_path) != files.get("weights_sha256")
            or _sha256_file(metadata_path) != files.get("metadata_sha256")
        ):
            raise ModelArtifactsUnavailable(
                f"Artifact checksum verification failed for {service!r}."
            )

        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ModelArtifactsUnavailable(
                f"Unable to read {service!r} metadata: {exc}"
            ) from exc

        features = metadata.get("feature_names")
        if (
            metadata.get("service") != service
            or not isinstance(features, list)
            or not features
            or not all(isinstance(feature, str) for feature in features)
            or features != sorted(set(features))
        ):
            raise ModelArtifactsUnavailable(
                f"Invalid or unordered feature schema for {service!r}."
            )
        expected_features = sorted(
            f"{service}_{suffix}" for suffix in FEATURE_SUFFIXES
        )
        if features != expected_features:
            raise ModelArtifactsUnavailable(
                f"Feature schema for {service!r} does not match the "
                "four-feature evaluator schema."
            )
        feature_sources = {
            feature: _feature_source(feature, service)
            for feature in features
        }
        if metadata.get("feature_query_keys") != feature_sources:
            raise ModelArtifactsUnavailable(
                f"Feature-to-Prometheus mapping mismatch for {service!r}."
            )
        saved_queries = metadata.get("prometheus_queries", {})
        saved_freshness_queries = metadata.get(
            "prometheus_freshness_queries",
            {},
        )
        query_keys = set(feature_sources.values())
        if any(
            saved_queries.get(key) != PROMETHEUS_QUERIES.get(key)
            or saved_freshness_queries.get(key) != FRESHNESS_QUERIES.get(key)
            for key in query_keys
        ):
            raise ModelArtifactsUnavailable(
                f"Prometheus query schema differs from the artifact for "
                f"{service!r}."
            )

        model_config = metadata.get("model_config", {})
        if (
            model_config.get("sequence_length") != evaluator.SEQ_LEN
            or model_config.get("hidden_size") != evaluator.HIDDEN_SIZE
            or model_config.get("num_layers") != evaluator.NUM_LAYERS
            or model_config.get("input_size") != len(features)
            or metadata.get("threshold_percentile")
            != evaluator.THRESHOLD_PERCENTILE
            or metadata.get("train_ratio") != evaluator.TRAIN_RATIO
            or metadata.get("calibration_ratio")
            != evaluator.CALIBRATION_RATIO
        ):
            raise ModelArtifactsUnavailable(
                f"Model configuration mismatch for {service!r}."
            )

        means = np.asarray(metadata.get("scaler_mean"), dtype=np.float32)
        scales = np.asarray(metadata.get("scaler_scale"), dtype=np.float32)
        threshold = metadata.get("threshold")
        feature_thresholds = metadata.get("feature_thresholds", {})
        healthy_mean = metadata.get("healthy_mean")
        healthy_std = metadata.get("healthy_std")
        feature_means = metadata.get("feature_means", {})
        feature_stds = metadata.get("feature_stds", {})
        z_threshold = metadata.get("z_threshold", DEFAULT_Z_THRESHOLD)
        step_seconds = metadata.get("step_seconds")
        if (
            means.shape != (len(features),)
            or scales.shape != (len(features),)
            or not np.isfinite(means).all()
            or not np.isfinite(scales).all()
            or (scales <= 0).any()
            or not isinstance(threshold, (int, float))
            or not math.isfinite(threshold)
            or threshold < 0
            or not isinstance(step_seconds, (int, float))
            or step_seconds <= 0
            or step_seconds != manifest_step
        ):
            raise ModelArtifactsUnavailable(
                f"Invalid scaler, threshold, or cadence for {service!r}."
            )
        if (
            not isinstance(feature_thresholds, dict)
            or not set(feature_thresholds).issubset(features)
            or any(
                not isinstance(feature, str)
                or isinstance(feature_threshold, bool)
                or not isinstance(feature_threshold, (int, float))
                or not math.isfinite(feature_threshold)
                or feature_threshold <= 0
                for feature, feature_threshold in feature_thresholds.items()
            )
        ):
            raise ModelArtifactsUnavailable(
                f"Invalid per-feature thresholds for {service!r}."
            )
        if (healthy_mean is None) != (healthy_std is None):
            raise ModelArtifactsUnavailable(
                f"Incomplete healthy baseline for {service!r}."
            )
        if healthy_mean is not None:
            if (
                isinstance(healthy_mean, bool)
                or not isinstance(healthy_mean, (int, float))
                or not math.isfinite(healthy_mean)
                or healthy_mean < 0
                or isinstance(healthy_std, bool)
                or not isinstance(healthy_std, (int, float))
                or not math.isfinite(healthy_std)
                or healthy_std <= 0
                or isinstance(z_threshold, bool)
                or not isinstance(z_threshold, (int, float))
                or not math.isfinite(z_threshold)
                or z_threshold <= 0
                or not isinstance(feature_means, dict)
                or not isinstance(feature_stds, dict)
                or set(feature_means) != set(features)
                or set(feature_stds) != set(features)
                or any(
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    or value < 0
                    for value in feature_means.values()
                )
                or any(
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    or value <= 0
                    for value in feature_stds.values()
                )
            ):
                raise ModelArtifactsUnavailable(
                    f"Invalid healthy baseline statistics for {service!r}."
                )
        else:
            healthy_mean = None
            healthy_std = None
            feature_means = {}
            feature_stds = {}
            z_threshold = DEFAULT_Z_THRESHOLD
        _validate_feature_compatibility(
            metadata,
            service,
            features,
            step_seconds,
        )

        model = evaluator.GRUAutoencoder(
            input_size=len(features),
            hidden_size=model_config["hidden_size"],
            num_layers=model_config["num_layers"],
        ).to(evaluator.DEVICE)
        try:
            state = torch.load(
                weights_path,
                map_location=evaluator.DEVICE,
                weights_only=True,
            )
            model.load_state_dict(state, strict=True)
        except (OSError, RuntimeError, TypeError) as exc:
            raise ModelArtifactsUnavailable(
                f"Unable to load model weights for {service!r}: {exc}"
            ) from exc
        model.eval()
        models[service] = {
            "model": model,
            "features": features,
            "feature_sources": feature_sources,
            "scaler_mean": means,
            "scaler_scale": scales,
            "threshold": float(threshold),
            "feature_thresholds": {
                feature: float(feature_threshold)
                for feature, feature_threshold in feature_thresholds.items()
            },
            "healthy_mean": (
                float(healthy_mean) if healthy_mean is not None else None
            ),
            "healthy_std": (
                float(healthy_std) if healthy_std is not None else None
            ),
            "feature_means": {
                feature: float(feature_mean)
                for feature, feature_mean in feature_means.items()
            },
            "feature_stds": {
                feature: float(feature_std)
                for feature, feature_std in feature_stds.items()
            },
            "z_threshold": float(z_threshold),
            "step_seconds": int(step_seconds),
            "metadata": metadata,
        }

    step_values = {item["step_seconds"] for item in models.values()}
    if len(step_values) != 1:
        raise ModelArtifactsUnavailable(
            "Service artifacts do not share one Prometheus sampling cadence."
        )
    return models


class LiveGruRcaAnalyzer:
    def __init__(
        self,
        artifact_dir: Path = ARTIFACT_DIR,
        prometheus_url: str = PROMETHEUS_URL,
    ):
        self.models = load_model_artifacts(artifact_dir)
        self.prometheus_url = prometheus_url.rstrip("/")
        self.step_seconds = next(iter(self.models.values()))["step_seconds"]
        self.sequence_length = evaluator.SEQ_LEN
        self._windows = {
            service: deque(maxlen=self.sequence_length)
            for service in evaluator.SERVICES
        }
        self._anomaly_since = {}
        self._lock = asyncio.Lock()

    def _parse_series(self, payload, query_key, kind):
        series_by_service = defaultdict(lambda: defaultdict(list))
        if not isinstance(payload, list):
            raise PrometheusUnavailable(
                f"Prometheus returned invalid {kind} series for {query_key}."
            )
        for series in payload:
            labels = series.get("metric", {})
            label = labels.get(LABEL_KEYS[query_key])
            if not label:
                continue
            service = _canonical_service(str(label))
            if service not in self.models:
                continue
            values = series.get("values", [])
            if not isinstance(values, list):
                raise PrometheusUnavailable(
                    f"Prometheus returned invalid samples for {query_key}."
                )
            for sample in values:
                if not isinstance(sample, list) or len(sample) != 2:
                    continue
                try:
                    evaluation_timestamp = round(float(sample[0]), 3)
                    value = float(sample[1])
                except (TypeError, ValueError):
                    continue
                if math.isfinite(evaluation_timestamp) and math.isfinite(value):
                    series_by_service[service][evaluation_timestamp].append(
                        value
                    )
        return series_by_service

    async def _fetch_history(self, end_timestamp):
        start_timestamp = end_timestamp - (
            self.sequence_length - 1
        ) * self.step_seconds
        jobs = {}
        query_keys = sorted({
            key
            for model_data in self.models.values()
            for key in model_data["feature_sources"].values()
        })
        for query_key in query_keys:
            jobs[("value", query_key)] = PROMETHEUS_QUERIES[query_key]
            jobs[("freshness", query_key)] = FRESHNESS_QUERIES[query_key]

        try:
            async with httpx.AsyncClient(timeout=20) as client:
                responses = await asyncio.gather(*(
                    client.get(
                        f"{self.prometheus_url}/api/v1/query_range",
                        params={
                            "query": query,
                            "start": start_timestamp,
                            "end": end_timestamp,
                            "step": f"{self.step_seconds}s",
                        },
                    )
                    for query in jobs.values()
                ))
        except httpx.HTTPError as exc:
            raise PrometheusUnavailable(
                f"Prometheus history query failed: {exc}"
            ) from exc

        output = {}
        for key, response in zip(jobs, responses):
            try:
                response.raise_for_status()
                payload = response.json()
            except (httpx.HTTPError, ValueError) as exc:
                raise PrometheusUnavailable(
                    f"Invalid Prometheus response for {key[1]}: {exc}"
                ) from exc
            if not isinstance(payload, dict) or payload.get("status") != "success":
                raise PrometheusUnavailable(
                    f"Prometheus query failed for {key[1]}."
                )
            data = payload.get("data", {})
            if (
                not isinstance(data, dict)
                or data.get("resultType") != "matrix"
            ):
                raise PrometheusUnavailable(
                    f"Prometheus returned a non-range result for {key[1]}."
                )
            output[key] = self._parse_series(
                data.get("result", []),
                key[1],
                key[0],
            )
        return start_timestamp, output

    @staticmethod
    def _aggregate(query_key, values):
        if query_key == "request_rate":
            return float(sum(values))
        return float(max(values))

    def _append_history(self, end_timestamp, start_timestamp, history):
        statuses = {}
        expected_timestamps = [
            round(start_timestamp + index * self.step_seconds, 3)
            for index in range(self.sequence_length)
        ]
        freshness_tolerance = MAX_STALENESS_SECONDS

        for service, model_data in self.models.items():
            buffer = self._windows[service]
            last_status = "insufficient_data"
            missing_features = set()
            stale_features = set()
            last_observed_values = {}
            last_observed_timestamps = {}

            for timestamp in expected_timestamps:
                feature_values = {}
                observed_features = set()
                source_timestamps = []
                row_missing = []
                row_stale = []
                for feature in model_data["features"]:
                    query_key = model_data["feature_sources"][feature]
                    values = history[("value", query_key)].get(
                        service,
                        {},
                    ).get(timestamp, [])
                    freshness_values = history[("freshness", query_key)].get(
                        service,
                        {},
                    ).get(timestamp, [])
                    if not freshness_values:
                        row_missing.append(feature)
                        continue

                    value = (
                        self._aggregate(query_key, values)
                        if values
                        else None
                    )
                    source_timestamp = max(freshness_values)
                    if (
                        timestamp - source_timestamp > freshness_tolerance
                        or source_timestamp - timestamp > freshness_tolerance
                    ):
                        row_stale.append(feature)
                        continue
                    source_timestamps.append(source_timestamp)
                    if value is not None:
                        feature_values[feature] = value
                        observed_features.add(feature)

                if row_stale or row_missing:
                    missing_features.update(row_missing)
                    stale_features.update(row_stale)
                    if buffer and timestamp >= buffer[-1]["timestamp"]:
                        buffer.clear()
                        self._anomaly_since.pop(service, None)
                    last_status = "stale_metrics" if row_stale else "missing_metrics"
                    continue

                if (
                    source_timestamps
                    and max(source_timestamps) - min(source_timestamps)
                    > MAX_STALENESS_SECONDS
                ):
                    row_stale.extend(model_data["features"])

                if row_stale:
                    stale_features.update(row_stale)
                    if buffer and timestamp >= buffer[-1]["timestamp"]:
                        buffer.clear()
                        self._anomaly_since.pop(service, None)
                    last_status = "stale_metrics"
                    continue

                load_feature = f"{service}_load"
                latency_feature = f"{service}_latency"
                load_value = feature_values.get(load_feature)
                for feature in model_data["features"]:
                    if feature in feature_values:
                        continue
                    is_idle_latency = (
                        feature == latency_feature
                        and load_value is not None
                        and load_value == 0
                    )
                    if is_idle_latency:
                        feature_values[feature] = 0.0
                        observed_features.add(feature)
                        continue

                    previous_timestamp = last_observed_timestamps.get(feature)
                    previous_value = last_observed_values.get(feature)
                    if (
                        previous_value is not None
                        and previous_timestamp is not None
                        and math.isclose(
                            timestamp - previous_timestamp,
                            self.step_seconds,
                            rel_tol=0.0,
                            abs_tol=SAMPLE_ALIGNMENT_TOLERANCE_SECONDS,
                        )
                    ):
                        feature_values[feature] = previous_value
                        continue

                    missing_features.add(feature)
                    last_status = "missing_metrics"

                if len(feature_values) != len(model_data["features"]):
                    if buffer and timestamp >= buffer[-1]["timestamp"]:
                        buffer.clear()
                        self._anomaly_since.pop(service, None)
                    continue

                if len(buffer) and (
                    timestamp - buffer[-1]["timestamp"]
                    > self.step_seconds * 1.5
                ):
                    buffer.clear()
                    self._anomaly_since.pop(service, None)

                if buffer and timestamp <= buffer[-1]["timestamp"]:
                    for feature in observed_features:
                        last_observed_values[feature] = feature_values[feature]
                        last_observed_timestamps[feature] = timestamp
                    continue
                ordered_values = [
                    feature_values[feature]
                    for feature in model_data["features"]
                ]
                buffer.append({
                    "timestamp": timestamp,
                    "values": np.asarray(ordered_values, dtype=np.float32),
                    "source_timestamps": source_timestamps,
                })
                for feature in observed_features:
                    last_observed_values[feature] = feature_values[feature]
                    last_observed_timestamps[feature] = timestamp
                last_status = "ready"

            latest_is_current = (
                bool(buffer)
                and abs(buffer[-1]["timestamp"] - end_timestamp)
                <= self.step_seconds * 0.1
            )
            ready = (
                len(buffer) == self.sequence_length
                and latest_is_current
            )
            statuses[service] = {
                "status": (
                    "ready"
                    if ready
                    else (
                        last_status
                        if last_status in {
                            "missing_metrics",
                            "stale_metrics",
                        }
                        else "insufficient_data"
                    )
                ),
                "samples_available": len(buffer),
                "samples_required": self.sequence_length,
                "missing_features": sorted(missing_features),
                "stale_features": sorted(stale_features),
            }
        return statuses

    def _score_ready_services(self, statuses):
        results = {}
        for service, status in statuses.items():
            if (
                status["status"] != "ready"
                or len(self._windows[service]) != self.sequence_length
            ):
                continue
            model_data = self.models[service]
            buffer = self._windows[service]
            raw_window = np.stack([
                sample["values"] for sample in buffer
            ]).astype(np.float32)
            scaled_window = scale_feature_window(raw_window, model_data)
            residuals, anomaly_scores = evaluator.calculate_residuals(
                model_data["model"],
                np.expand_dims(scaled_window, axis=0),
            )
            score = float(anomaly_scores[0])
            threshold = model_data["threshold"]
            feature_residuals = residuals[0]
            contributions = [
                {
                    "metric": feature,
                    "mse_residual": float(feature_residuals[index]),
                    "share_of_score": (
                        float(feature_residuals[index] / score)
                        if score > 0
                        else 0.0
                    ),
                }
                for index, feature in enumerate(model_data["features"])
            ]
            contributions.sort(
                key=lambda item: item["mse_residual"],
                reverse=True,
            )
            if model_data["healthy_mean"] is not None:
                service_z = (
                    score - model_data["healthy_mean"]
                ) / model_data["healthy_std"]
                feature_z_scores = [
                    (
                        item["mse_residual"]
                        - model_data["feature_means"][item["metric"]]
                    )
                    / model_data["feature_stds"][item["metric"]]
                    for item in contributions
                ]
                effective_z = max(service_z, *feature_z_scores)
                z_threshold = model_data["z_threshold"]
                is_anomaly = effective_z > z_threshold
                severity_ratio = max(0.0, effective_z / z_threshold)
            else:
                effective_z = score / max(threshold, 1e-8)
                is_anomaly = score > threshold
                severity_ratio = effective_z
            results[service] = {
                "service": service,
                "anomaly_score": score,
                "threshold": threshold,
                "is_anomaly": is_anomaly,
                "severity_ratio": severity_ratio,
                "top_metrics": contributions[:5],
                "sample_timestamp": float(buffer[-1]["timestamp"]),
            }
        return results

    async def analyze(self):
        async with self._lock:
            end_timestamp = (
                math.floor(time.time() / self.step_seconds)
                * self.step_seconds
            )
            start_timestamp, history = await self._fetch_history(
                end_timestamp
            )
            service_statuses = self._append_history(
                end_timestamp,
                start_timestamp,
                history,
            )
            service_results = await asyncio.to_thread(
                self._score_ready_services,
                service_statuses,
            )

            ranking_input = {}
            for service, result in service_results.items():
                if not result["is_anomaly"]:
                    self._anomaly_since.pop(service, None)
                    continue
                self._anomaly_since.setdefault(
                    service,
                    result["sample_timestamp"],
                )
                onset_timestamp = self._anomaly_since[service]
                onset_step = max(
                    0,
                    int(
                        (result["sample_timestamp"] - onset_timestamp)
                        / self.step_seconds
                    ),
                )
                result["onset_timestamp"] = datetime.fromtimestamp(
                    onset_timestamp,
                    tz=timezone.utc,
                ).isoformat()
                result["onset_step"] = onset_step
                ranking_input[service] = {
                    "severity_ratio": result["severity_ratio"],
                    "onset_step": onset_step,
                    "detection_rate": None,
                    "fpr": None,
                    "top_metrics": result["top_metrics"],
                }

            ranked = evaluator.rank_root_causes(ranking_input)
            candidates = []
            for candidate in ranked[:5]:
                evidence = service_results[candidate["service"]]
                candidates.append({
                    **candidate,
                    "anomaly_score": evidence["anomaly_score"],
                    "threshold": evidence["threshold"],
                    "severity_ratio": evidence["severity_ratio"],
                    "onset_timestamp": evidence["onset_timestamp"],
                    "detection_onset_steps": evidence["onset_step"],
                    "supporting_features": evidence["top_metrics"],
                    "interpretation": (
                        "Ranked root-cause candidate; not proven causality."
                    ),
                })

            ready_service_count = sum(
                item["status"] == "ready"
                for item in service_statuses.values()
            )
            if candidates:
                overall_status = "anomalies_detected"
            elif ready_service_count == len(evaluator.SERVICES):
                overall_status = "no_anomalies_detected"
            elif ready_service_count:
                overall_status = "partial_data"
            else:
                overall_status = "insufficient_data"

            service_output = []
            for service in evaluator.SERVICES:
                status = service_statuses[service]
                result = service_results.get(service)
                service_output.append({
                    "service": service,
                    **status,
                    **(
                        {
                            key: result[key]
                            for key in (
                                "anomaly_score",
                                "threshold",
                                "is_anomaly",
                                "severity_ratio",
                                "top_metrics",
                                "onset_timestamp",
                                "onset_step",
                            )
                            if key in result
                        }
                        if result
                        else {}
                    ),
                })

            return {
                "status": overall_status,
                "source": "prometheus",
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "data_window": {
                    "start": datetime.fromtimestamp(
                        start_timestamp,
                        tz=timezone.utc,
                    ).isoformat(),
                    "end": datetime.fromtimestamp(
                        end_timestamp,
                        tz=timezone.utc,
                    ).isoformat(),
                    "step_seconds": self.step_seconds,
                    "sequence_length": self.sequence_length,
                },
                "services": service_output,
                "suspicious_services": [
                    service
                    for service in service_output
                    if service.get("is_anomaly")
                ],
                "ranking": {
                    "method": (
                        "Existing Personalized PageRank on the reversed "
                        "Online Boutique dependency graph"
                    ),
                    "top1": candidates[0] if candidates else None,
                    "top3": candidates[:3],
                    "top5": candidates[:5],
                    "candidates": candidates,
                },
                "detection_onset_semantics": (
                    "First anomaly observed by this application process; "
                    "not the proven start of the underlying incident."
                ),
                "root_cause_disclaimer": (
                    "Candidates are ranked from anomaly evidence and service "
                    "dependencies; they do not prove causality."
                ),
            }
