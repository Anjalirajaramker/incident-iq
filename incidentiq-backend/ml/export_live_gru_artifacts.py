from __future__ import annotations

import hashlib
import json
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from ml import evaluate_gru_rca as evaluator
from ml.live_gru_rca import (
    ARTIFACT_DIR,
    FEATURE_COMPATIBILITY_SCHEMA_VERSION,
    FEATURE_QUERY_KEYS,
    EXPECTED_SAMPLE_STEP_SECONDS,
    FRESHNESS_QUERIES,
)
from app.metrics import queries as PROMETHEUS_QUERIES


EXPECTED_EXPERIMENTS = 125
FEATURE_UNIT_CONTRACT = {
    "cpu": {
        "quantity": "CPU utilization",
        "unit": "percent (0-100)",
        "median": 6.22,
        "max": 44.50,
    },
    "latency": {
        "quantity": "RPC latency",
        "unit": "seconds",
        "median": 0.00485,
        "max": 0.212,
    },
    "load": {
        "quantity": "request load",
        "unit": "requests per minute",
        "median": 100.0,
        "max": 1252.0,
    },
    "mem": {
        "quantity": "memory usage",
        "unit": "bytes",
        "median": 39190528.0,
        "max": 99430400.0,
    },
}
FEATURE_COLUMN_SOURCES = {
    "cpu": ("cpu",),
    "latency": ("latency", "latency-90"),
    "load": ("load", "workload"),
    "mem": ("mem",),
}
FEATURE_QUERY_SCHEMA_KEYS = tuple(sorted(set(FEATURE_QUERY_KEYS.values())))


def _sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path, payload):
    path.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _query_schema(query_keys):
    return (
        {key: PROMETHEUS_QUERIES[key] for key in query_keys},
        {key: FRESHNESS_QUERIES[key] for key in query_keys},
    )


def _experiment_folders():
    folders = sorted(
        folder
        for folder in evaluator.DATASET_DIR.glob("re1ob_*")
        if folder.is_dir()
        and (folder / "metrics.parquet").is_file()
        and (folder / "inject_time.txt").is_file()
    )
    if len(folders) != EXPECTED_EXPERIMENTS:
        raise RuntimeError(
            f"Expected {EXPECTED_EXPERIMENTS} RCAEval experiments; "
            f"found {len(folders)}."
        )
    if any(evaluator.parse_experiment(folder) is None for folder in folders):
        raise RuntimeError(
            "At least one dataset folder does not match the evaluator schema."
        )
    return folders


def _dataset_step(df, folder):
    timestamps = pd.to_numeric(df["time"], errors="coerce").to_numpy(
        dtype=np.float64
    )
    if len(timestamps) < 2 or not np.isfinite(timestamps).all():
        raise RuntimeError(f"Invalid timestamps in {folder.name}.")
    intervals = np.diff(timestamps)
    if (intervals <= 0).any():
        raise RuntimeError(
            f"Non-increasing timestamps in {folder.name}."
        )
    values, counts = np.unique(intervals, return_counts=True)
    step = float(values[np.argmax(counts)])
    if not np.allclose(intervals, step, rtol=0.0, atol=1e-6):
        raise RuntimeError(
            f"Irregular timestamp intervals in {folder.name}; "
            "cannot export a fixed-cadence live model."
        )
    if not np.isclose(step, round(step), rtol=0.0, atol=1e-6):
        raise RuntimeError(
            f"Non-integer dataset cadence in {folder.name}: {step}."
        )
    return int(round(step))


def _split_normal_data(df, service, injection_time, features, folder):
    normal_df = df.loc[df["time"] < injection_time].copy()
    if len(normal_df) < evaluator.SEQ_LEN * 4:
        raise RuntimeError(
            f"Insufficient pre-injection rows for {service} in {folder.name}."
        )

    train_end = int(len(normal_df) * evaluator.TRAIN_RATIO)
    calibration_end = int(
        len(normal_df)
        * (evaluator.TRAIN_RATIO + evaluator.CALIBRATION_RATIO)
    )
    train_df = normal_df.iloc[:train_end]
    calibration_df = normal_df.iloc[train_end:calibration_end]
    if (
        len(train_df) < evaluator.SEQ_LEN
        or len(calibration_df) < evaluator.SEQ_LEN
    ):
        raise RuntimeError(
            f"Insufficient train/calibration rows for {service} "
            f"in {folder.name}."
        )

    return (
        evaluator.clean_features(train_df, features),
        evaluator.clean_features(calibration_df, features),
    )


def _normalize_service_features(df, service, folder):
    normalized = df.loc[:, ["time"]].copy()
    for canonical_suffix, source_suffixes in FEATURE_COLUMN_SOURCES.items():
        candidates = [
            f"{service}_{suffix}"
            for suffix in source_suffixes
            if f"{service}_{suffix}" in df.columns
            and pd.api.types.is_numeric_dtype(df[f"{service}_{suffix}"])
        ]
        if not candidates:
            p50_column = f"{service}_latency-50"
            if (
                canonical_suffix == "latency"
                and p50_column in df.columns
                and not any(
                    f"{service}_{suffix}" in df.columns
                    for suffix in source_suffixes
                )
            ):
                raise RuntimeError(
                    f"Only p50 latency is available for {service} in "
                    f"{folder.name}; the canonical latency feature uses "
                    "p90 when the source has percentile columns."
                )
            raise RuntimeError(
                f"Missing numeric {service}_{canonical_suffix} feature "
                f"in {folder.name}; checked source suffixes "
                f"{source_suffixes}."
            )
        normalized[f"{service}_{canonical_suffix}"] = df[candidates[0]]

    features = evaluator.get_service_columns(normalized, service)
    expected_features = sorted(
        f"{service}_{suffix}" for suffix in FEATURE_COLUMN_SOURCES
    )
    if features != expected_features:
        raise RuntimeError(
            f"Unable to normalize the four canonical features for "
            f"{service} in {folder.name}: {features}."
        )
    return normalized, features


def _verified_feature_compatibility(features, step_seconds, service):
    return {
        "schema_version": FEATURE_COMPATIBILITY_SCHEMA_VERSION,
        "status": "verified",
        "service_population": list(evaluator.SERVICES),
        "sample_interval_seconds": step_seconds,
        "features": {
            feature: {
                "status": "verified",
                "training": {
                    "column": feature,
                    **{
                        key: FEATURE_UNIT_CONTRACT[
                            feature.rsplit("_", 1)[-1]
                        ][key]
                        for key in ("quantity", "unit")
                    },
                    "aggregation": (
                        "one-second cadence; source aggregation unverified"
                    ),
                    "population": service,
                    "empirical_reference": (
                        "re1ob_adservice_cpu_1/metrics.parquet"
                    ),
                },
                "live": {
                    "source_query_key": FEATURE_QUERY_KEYS[
                        feature.rsplit("_", 1)[-1]
                    ],
                    "promql": PROMETHEUS_QUERIES[
                        FEATURE_QUERY_KEYS[feature.rsplit("_", 1)[-1]]
                    ],
                    **{
                        key: FEATURE_UNIT_CONTRACT[
                            feature.rsplit("_", 1)[-1]
                        ][key]
                        for key in ("quantity", "unit")
                    },
                    "aggregation": (
                        "one-second cadence; source aggregation unverified"
                    ),
                    "population": service,
                },
                "empirical_baseline": FEATURE_UNIT_CONTRACT[
                    feature.rsplit("_", 1)[-1]
                ],
            }
            for feature in features
        },
    }


def _load_training_blocks(folders):
    training = {
        service: {
            "features": None,
            "train_raw_blocks": [],
            "calibration_raw_blocks": [],
            "experiment_count": 0,
        }
        for service in evaluator.SERVICES
    }
    step_seconds = None
    for folder in folders:
        df = pd.read_parquet(folder / "metrics.parquet")
        if "time" not in df.columns:
            raise RuntimeError(f"Missing time column in {folder.name}.")
        df = df.sort_values("time").reset_index(drop=True)
        current_step = _dataset_step(df, folder)
        if step_seconds is None:
            step_seconds = current_step
        elif current_step != step_seconds:
            raise RuntimeError(
                "The dataset does not have one consistent sampling cadence."
            )

        injection_time = int(
            (folder / "inject_time.txt").read_text(encoding="utf-8").strip()
        )
        for service, service_data in training.items():
            normalized_df, current_features = _normalize_service_features(
                df,
                service,
                folder,
            )
            if service_data["features"] is None:
                service_data["features"] = current_features
            elif current_features != service_data["features"]:
                raise RuntimeError(
                    f"Feature schema mismatch for {service} in {folder.name}: "
                    f"{current_features} != {service_data['features']}"
                )

            train_raw, calibration_raw = _split_normal_data(
                normalized_df,
                service,
                injection_time,
                current_features,
                folder,
            )
            service_data["train_raw_blocks"].append(train_raw)
            service_data["calibration_raw_blocks"].append(calibration_raw)
            service_data["experiment_count"] += 1

    return training, step_seconds


def _export_service(service, service_data, step_seconds, output_dir):
    features = service_data["features"]
    train_raw_blocks = service_data["train_raw_blocks"]
    calibration_raw_blocks = service_data["calibration_raw_blocks"]
    train_experiment_count = service_data["experiment_count"]

    if not features:
        raise RuntimeError(f"No training feature schema for {service}.")

    unsupported = [
        feature
        for feature in features
        if not feature.startswith(f"{service}_")
        or feature[len(service) + 1:] not in FEATURE_QUERY_KEYS
    ]
    if unsupported:
        raise RuntimeError(
            f"No Prometheus mapping exists for {service} features: "
            f"{unsupported}"
        )

    scaler = StandardScaler()
    scaler.fit(np.concatenate(train_raw_blocks, axis=0))
    train_window_blocks = [
        evaluator.make_windows(
            scaler.transform(block).astype(np.float32)
        )
        for block in train_raw_blocks
    ]
    calibration_window_blocks = [
        evaluator.make_windows(
            scaler.transform(block).astype(np.float32)
        )
        for block in calibration_raw_blocks
    ]
    train_window_blocks = [
        windows for windows in train_window_blocks if len(windows)
    ]
    calibration_window_blocks = [
        windows for windows in calibration_window_blocks if len(windows)
    ]
    if not train_window_blocks or not calibration_window_blocks:
        raise RuntimeError(
            f"No complete train/calibration windows for {service}."
        )
    train_windows = np.concatenate(
        train_window_blocks,
        axis=0,
    )
    calibration_windows = np.concatenate(
        calibration_window_blocks,
        axis=0,
    )

    model = evaluator.train_autoencoder(
        train_windows,
        input_size=len(features),
    )
    _, calibration_scores = evaluator.calculate_residuals(
        model,
        calibration_windows,
    )
    threshold = float(
        np.percentile(
            calibration_scores,
            evaluator.THRESHOLD_PERCENTILE,
        )
    )

    weights_name = f"{service}.state.pt"
    metadata_name = f"{service}.metadata.json"
    weights_path = output_dir / weights_name
    metadata_path = output_dir / metadata_name
    torch.save(
        {
            key: value.detach().cpu()
            for key, value in model.state_dict().items()
        },
        weights_path,
    )

    used_query_keys = sorted({
        FEATURE_QUERY_KEYS[feature[len(service) + 1:]]
        for feature in features
    })
    prometheus_queries, freshness_queries = _query_schema(used_query_keys)
    metadata = {
        "service": service,
        "feature_names": features,
        "feature_query_keys": {
            feature: FEATURE_QUERY_KEYS[feature[len(service) + 1:]]
            for feature in features
        },
        "feature_compatibility": _verified_feature_compatibility(
            features,
            step_seconds,
            service,
        ),
        "prometheus_queries": prometheus_queries,
        "prometheus_freshness_queries": freshness_queries,
        "model_config": {
            "input_size": len(features),
            "hidden_size": evaluator.HIDDEN_SIZE,
            "num_layers": evaluator.NUM_LAYERS,
            "sequence_length": evaluator.SEQ_LEN,
        },
        "train_ratio": evaluator.TRAIN_RATIO,
        "calibration_ratio": evaluator.CALIBRATION_RATIO,
        "threshold_percentile": evaluator.THRESHOLD_PERCENTILE,
        "threshold": threshold,
        "calibration_windows": int(len(calibration_scores)),
        "training_windows": int(len(train_windows)),
        "training_experiments": train_experiment_count,
        "step_seconds": step_seconds,
        "scaler_mean": scaler.mean_.astype(float).tolist(),
        "scaler_scale": scaler.scale_.astype(float).tolist(),
        "scaler_training_rows": int(scaler.n_samples_seen_),
        "training_config": {
            "epochs": evaluator.EPOCHS,
            "batch_size": evaluator.BATCH_SIZE,
            "learning_rate": evaluator.LEARNING_RATE,
            "random_state": evaluator.RANDOM_STATE,
            "train_ratio": evaluator.TRAIN_RATIO,
            "calibration_ratio": evaluator.CALIBRATION_RATIO,
        },
        "source_dataset": str(evaluator.DATASET_DIR),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_data_policy": (
            "Only pre-injection normal data; first 60% per experiment "
            "for fitting and next 20% for calibration."
        ),
    }
    _write_json(metadata_path, metadata)

    return {
        "weights": weights_name,
        "metadata": metadata_name,
        "weights_sha256": _sha256_file(weights_path),
        "metadata_sha256": _sha256_file(metadata_path),
        "feature_names": features,
        "threshold": threshold,
        "train_windows": int(len(train_windows)),
        "calibration_windows": int(len(calibration_scores)),
    }


def main():
    folders = _experiment_folders()
    training, step_seconds = _load_training_blocks(folders)
    if step_seconds != EXPECTED_SAMPLE_STEP_SECONDS:
        raise RuntimeError(
            "Live GRU artifacts require one-second RCAEval row cadence; "
            f"found {step_seconds} seconds."
        )

    random.seed(evaluator.RANDOM_STATE)
    np.random.seed(evaluator.RANDOM_STATE)
    torch.manual_seed(evaluator.RANDOM_STATE)
    torch.set_num_threads(1)

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_queries, manifest_freshness_queries = _query_schema(
        FEATURE_QUERY_SCHEMA_KEYS
    )
    artifacts = {}
    for service in evaluator.SERVICES:
        print(
            f"Exporting offline-trained GRU artifact for {service}...",
            flush=True,
        )
        artifacts[service] = _export_service(
            service,
            training[service],
            step_seconds,
            ARTIFACT_DIR,
        )

    manifest = {
        "artifact_version": datetime.now(timezone.utc).strftime(
            "%Y%m%dT%H%M%S%fZ"
        ),
        "services": list(evaluator.SERVICES),
        "source_dataset": str(evaluator.DATASET_DIR),
        "experiment_count": len(folders),
        "step_seconds": step_seconds,
        "sequence_length": evaluator.SEQ_LEN,
        "threshold_percentile": evaluator.THRESHOLD_PERCENTILE,
        "model_config": {
            "hidden_size": evaluator.HIDDEN_SIZE,
            "num_layers": evaluator.NUM_LAYERS,
            "epochs": evaluator.EPOCHS,
            "batch_size": evaluator.BATCH_SIZE,
            "learning_rate": evaluator.LEARNING_RATE,
        },
        "empirical_feature_units": FEATURE_UNIT_CONTRACT,
        "prometheus_queries": manifest_queries,
        "prometheus_freshness_queries": manifest_freshness_queries,
        "feature_compatibility": {
            "schema_version": FEATURE_COMPATIBILITY_SCHEMA_VERSION,
            "status": "verified",
            "service_population": list(evaluator.SERVICES),
            "sample_interval_seconds": step_seconds,
            "verification_scope": (
                "empirical feature units; source metric definitions and "
                "aggregation remain unverified"
            ),
            "empirical_reference": (
                "re1ob_adservice_cpu_1/metrics.parquet"
            ),
        },
        "artifacts": artifacts,
    }
    _write_json(ARTIFACT_DIR / "manifest.json", manifest)
    print(f"Live GRU artifacts exported to {ARTIFACT_DIR}", flush=True)


if __name__ == "__main__":
    main()
