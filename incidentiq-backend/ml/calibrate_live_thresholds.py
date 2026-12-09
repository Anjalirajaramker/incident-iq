from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx
import numpy as np

from ml import evaluate_gru_rca as evaluator
from ml.live_gru_rca import (
    ARTIFACT_DIR,
    FEATURE_SUFFIXES,
    load_model_artifacts,
)


DEFAULT_ANALYZE_URL = "http://localhost:8000/incidents/live/analyze"
REQUEST_TIMEOUT_SECONDS = 20.0
DEFAULT_Z_THRESHOLD = 3.0
SIGMA_RELATIVE_FLOOR = 0.05
SIGMA_ABSOLUTE_FLOOR = 0.15


def _validated_samples(values, description):
    samples = np.asarray(values, dtype=np.float64)
    if (
        samples.ndim != 1
        or samples.size == 0
        or not np.isfinite(samples).all()
        or (samples < 0).any()
    ):
        raise ValueError(f"Invalid healthy samples for {description}.")
    return samples


def _floored_std(samples):
    mean = float(np.mean(samples))
    std = float(np.std(samples))
    floor = max(
        SIGMA_RELATIVE_FLOOR * max(mean, 1.0),
        SIGMA_ABSOLUTE_FLOOR,
    )
    return mean, max(std, floor)


def calculate_baseline_statistics(
    scores_by_service,
    residuals_by_service,
    z_threshold=DEFAULT_Z_THRESHOLD,
):
    if (
        set(scores_by_service) != set(evaluator.SERVICES)
        or set(residuals_by_service) != set(evaluator.SERVICES)
    ):
        raise ValueError(
            "Healthy samples must cover exactly the five GRU services."
        )
    if (
        isinstance(z_threshold, bool)
        or not isinstance(z_threshold, (int, float))
        or not math.isfinite(z_threshold)
        or z_threshold <= 0
    ):
        raise ValueError("z_threshold must be a positive finite number.")

    baselines = {}
    sample_counts = set()
    for service in evaluator.SERVICES:
        scores = _validated_samples(
            scores_by_service[service],
            f"{service} anomaly score",
        )
        expected_features = {
            f"{service}_{suffix}" for suffix in FEATURE_SUFFIXES
        }
        feature_samples = residuals_by_service[service]
        if (
            not isinstance(feature_samples, dict)
            or set(feature_samples) != expected_features
        ):
            raise ValueError(
                f"Healthy feature residuals for {service!r} must cover "
                "exactly the four model features."
            )

        sample_counts.add(scores.size)
        healthy_mean, healthy_std = _floored_std(scores)
        feature_means = {}
        feature_stds = {}
        feature_thresholds = {}
        for feature in sorted(expected_features):
            residuals = _validated_samples(
                feature_samples[feature],
                feature,
            )
            if residuals.size != scores.size:
                raise ValueError(
                    f"Healthy samples for {feature!r} do not match "
                    "the service score sample count."
                )
            mean, std = _floored_std(residuals)
            feature_means[feature] = mean
            feature_stds[feature] = std
            feature_thresholds[feature] = mean + z_threshold * std

        baselines[service] = {
            "samples": int(scores.size),
            "healthy_mean": healthy_mean,
            "healthy_std": healthy_std,
            "feature_means": feature_means,
            "feature_stds": feature_stds,
            "z_threshold": float(z_threshold),
            "threshold": healthy_mean + z_threshold * healthy_std,
            "feature_thresholds": feature_thresholds,
        }

    if len(sample_counts) != 1:
        raise ValueError(
            "All services must have the same positive calibration sample count."
        )
    return baselines


def _extract_ready_data(payload):
    if not isinstance(payload, dict):
        raise ValueError("Live analyze response must be a JSON object.")
    services = payload.get("services")
    if not isinstance(services, list):
        raise ValueError("Live analyze response has no services list.")

    records = {}
    for service_record in services:
        if not isinstance(service_record, dict):
            raise ValueError(
                "Live analyze response contains an invalid service."
            )
        service = service_record.get("service")
        if not isinstance(service, str):
            raise ValueError(
                "Live analyze response has an invalid service name."
            )
        if service in records:
            raise ValueError(f"Duplicate service in live response: {service!r}.")
        records[service] = service_record

    if set(records) != set(evaluator.SERVICES):
        raise ValueError(
            "Live analyze response does not contain exactly the five "
            "expected services."
        )

    scores = {}
    feature_residuals = {}
    for service in evaluator.SERVICES:
        record = records[service]
        available = record.get("samples_available")
        if (
            record.get("status") != "ready"
            or isinstance(available, bool)
            or not isinstance(available, int)
            or available < evaluator.SEQ_LEN
        ):
            raise ValueError(
                f"{service} is not ready with a complete "
                f"{evaluator.SEQ_LEN}-step window."
            )
        score = record.get("anomaly_score")
        if (
            isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not math.isfinite(score)
            or score < 0
        ):
            raise ValueError(
                f"Live analyze response has no valid MSE for {service!r}."
            )
        scores[service] = float(score)

        expected_features = {
            f"{service}_{suffix}" for suffix in FEATURE_SUFFIXES
        }
        top_metrics = record.get("top_metrics")
        if not isinstance(top_metrics, list):
            raise ValueError(
                f"Live analyze response has no feature residuals for "
                f"{service!r}."
            )
        residuals = {}
        for metric_record in top_metrics:
            if not isinstance(metric_record, dict):
                raise ValueError(
                    f"Live analyze response has an invalid feature residual "
                    f"for {service!r}."
                )
            metric = metric_record.get("metric")
            residual = metric_record.get("mse_residual")
            if (
                not isinstance(metric, str)
                or isinstance(residual, bool)
                or not isinstance(residual, (int, float))
                or not math.isfinite(residual)
                or residual < 0
                or metric in residuals
            ):
                raise ValueError(
                    f"Live analyze response has an invalid feature residual "
                    f"for {service!r}."
                )
            residuals[metric] = float(residual)
        if set(residuals) != expected_features:
            raise ValueError(
                f"Live analyze response does not contain exactly the four "
                f"feature residuals for {service!r}."
            )
        feature_residuals[service] = residuals

    return scores, feature_residuals


def _extract_ready_scores(payload):
    scores, _ = _extract_ready_data(payload)
    return scores


def collect_healthy_scores(url, samples, interval):
    scores_by_service = {
        service: [] for service in evaluator.SERVICES
    }
    residuals_by_service = {
        service: {
            f"{service}_{suffix}": []
            for suffix in FEATURE_SUFFIXES
        }
        for service in evaluator.SERVICES
    }
    with httpx.Client(timeout=REQUEST_TIMEOUT_SECONDS) as client:
        for sample_index in range(samples):
            response = client.get(url)
            response.raise_for_status()
            scores, feature_residuals = _extract_ready_data(response.json())
            for service, score in scores.items():
                scores_by_service[service].append(score)
            for service, residuals in feature_residuals.items():
                for metric, residual in residuals.items():
                    residuals_by_service[service][metric].append(residual)
            print(
                f"Collected healthy sample "
                f"{sample_index + 1}/{samples}.",
                flush=True,
            )
            if sample_index + 1 < samples:
                time.sleep(interval)
    return scores_by_service, residuals_by_service


def _json_bytes(payload):
    return (
        json.dumps(payload, indent=2, allow_nan=False) + "\n"
    ).encode("utf-8")


def _atomic_write(path, content):
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            temporary_file.write(content)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def persist_baselines(artifact_dir, baselines):
    artifact_dir = Path(artifact_dir)
    models = load_model_artifacts(artifact_dir)
    if set(models) != set(evaluator.SERVICES):
        raise ValueError("Validated artifacts do not contain all services.")
    if set(baselines) != set(evaluator.SERVICES):
        raise ValueError("Threshold calibration must cover all five services.")
    sample_counts = [baseline.get("samples") for baseline in baselines.values()]
    if (
        not all(
            isinstance(count, int)
            and not isinstance(count, bool)
            and count > 0
            for count in sample_counts
        )
        or len(set(sample_counts)) != 1
    ):
        raise ValueError(
            "All services must have the same positive calibration sample count."
        )
    sample_count = sample_counts[0]

    manifest_path = artifact_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    artifact_entries = manifest.get("artifacts")
    if not isinstance(artifact_entries, dict):
        raise ValueError("Artifact manifest has no service artifact entries.")

    calibrated_at = datetime.now(timezone.utc).isoformat()
    metadata_updates = []
    for service in evaluator.SERVICES:
        entry = artifact_entries.get(service)
        if not isinstance(entry, dict):
            raise ValueError(f"Manifest entry is missing for {service!r}.")
        metadata_name = entry.get("metadata")
        if (
            not isinstance(metadata_name, str)
            or Path(metadata_name).name != metadata_name
        ):
            raise ValueError(f"Invalid metadata path for {service!r}.")

        metadata_path = artifact_dir / metadata_name
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("service") != service:
            raise ValueError(f"Metadata service mismatch for {service!r}.")
        baseline = baselines[service]
        expected_features = {
            f"{service}_{suffix}" for suffix in FEATURE_SUFFIXES
        }
        feature_means = baseline.get("feature_means")
        feature_stds = baseline.get("feature_stds")
        feature_thresholds = baseline.get("feature_thresholds")
        numeric_values = (
            baseline.get("healthy_mean"),
            baseline.get("healthy_std"),
            baseline.get("z_threshold"),
            baseline.get("threshold"),
        )
        if (
            any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                for value in numeric_values
            )
            or baseline["healthy_mean"] < 0
            or baseline["healthy_std"] <= 0
            or baseline["z_threshold"] <= 0
            or baseline["threshold"] < 0
            or not isinstance(feature_means, dict)
            or not isinstance(feature_stds, dict)
            or not isinstance(feature_thresholds, dict)
            or set(feature_means) != expected_features
            or set(feature_stds) != expected_features
            or set(feature_thresholds) != expected_features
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
            or any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
                for value in feature_thresholds.values()
            )
        ):
            raise ValueError(f"Invalid healthy baseline for {service!r}.")

        threshold = float(baseline["threshold"])
        metadata["healthy_mean"] = float(baseline["healthy_mean"])
        metadata["healthy_std"] = float(baseline["healthy_std"])
        metadata["feature_means"] = {
            feature: float(feature_means[feature])
            for feature in sorted(expected_features)
        }
        metadata["feature_stds"] = {
            feature: float(feature_stds[feature])
            for feature in sorted(expected_features)
        }
        metadata["z_threshold"] = float(baseline["z_threshold"])
        metadata["threshold"] = threshold
        metadata["feature_thresholds"] = {
            feature: float(feature_thresholds[feature])
            for feature in sorted(expected_features)
        }
        metadata["live_threshold_calibration"] = {
            "calibrated_at_utc": calibrated_at,
            "method": "healthy_mean + z_threshold * floored_healthy_std",
            "sigma_floor": (
                "max(population_std, 0.05 * max(mean, 1.0), 0.15)"
            ),
            "samples": baseline["samples"],
        }
        content = _json_bytes(metadata)
        entry["threshold"] = threshold
        entry["metadata_sha256"] = hashlib.sha256(content).hexdigest()
        metadata_updates.append((metadata_path, content))

    manifest["threshold_calibration"] = {
        "calibrated_at_utc": calibrated_at,
        "sample_count": sample_count,
        "healthy_traffic_required": True,
        "method": "healthy_mean + z_threshold * floored_healthy_std",
        "sigma_floor": "max(population_std, 0.05 * max(mean, 1.0), 0.15)",
        "z_threshold": baselines[evaluator.SERVICES[0]]["z_threshold"],
    }

    for path, content in metadata_updates:
        _atomic_write(path, content)
    _atomic_write(manifest_path, _json_bytes(manifest))

    updated_models = load_model_artifacts(artifact_dir)
    if any(
        updated_models[service]["healthy_mean"]
        != float(baselines[service]["healthy_mean"])
        or updated_models[service]["healthy_std"]
        != float(baselines[service]["healthy_std"])
        or updated_models[service]["z_threshold"]
        != float(baselines[service]["z_threshold"])
        for service in evaluator.SERVICES
    ):
        raise RuntimeError(
            "Reloaded artifacts do not contain calibrated baselines."
        )
    return calibrated_at


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Calibrate live GRU thresholds from repeated samples taken "
            "during known healthy traffic."
        )
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=30,
        help="Number of healthy analyze responses to collect (default: 30).",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=2.0,
        help="Seconds between samples (default: 2.0).",
    )
    parser.add_argument(
        "--url",
        default=DEFAULT_ANALYZE_URL,
        help=f"Live analyze endpoint (default: {DEFAULT_ANALYZE_URL}).",
    )
    parser.add_argument(
        "--z-threshold",
        type=float,
        default=DEFAULT_Z_THRESHOLD,
        help=(
            "Standard-deviation threshold for anomaly detection "
            f"(default: {DEFAULT_Z_THRESHOLD})."
        ),
    )
    args = parser.parse_args(argv)
    if args.samples < 1:
        parser.error("--samples must be at least 1.")
    if not math.isfinite(args.interval) or args.interval < 0:
        parser.error("--interval must be a finite, non-negative number.")
    if not math.isfinite(args.z_threshold) or args.z_threshold <= 0:
        parser.error("--z-threshold must be a positive finite number.")

    load_model_artifacts(ARTIFACT_DIR)
    scores_by_service, residuals_by_service = collect_healthy_scores(
        args.url,
        args.samples,
        args.interval,
    )
    baselines = calculate_baseline_statistics(
        scores_by_service,
        residuals_by_service,
        args.z_threshold,
    )
    calibrated_at = persist_baselines(
        ARTIFACT_DIR,
        baselines,
    )
    print(f"Thresholds calibrated at {calibrated_at}.", flush=True)
    for service in evaluator.SERVICES:
        print(
            f"{service}: {baselines[service]['threshold']:.8f} "
            f"(healthy mean {baselines[service]['healthy_mean']:.8f}, "
            f"sigma {baselines[service]['healthy_std']:.8f})",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
