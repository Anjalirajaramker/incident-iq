import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from app.metrics import (
    SERVICE_FRESHNESS_QUERIES,
    SERVICE_METRIC_QUERIES,
    queries as prometheus_queries,
)
from ml import calibrate_live_thresholds as threshold_calibrator
from ml import evaluate_gru_rca as evaluator
from ml import export_live_gru_artifacts as exporter
from ml.live_gru_rca import (
    FEATURE_QUERY_KEYS,
    FEATURE_SUFFIXES,
    FRESHNESS_QUERIES,
    LABEL_KEYS,
    LiveGruRcaAnalyzer,
    _canonical_service,
    load_model_artifacts,
    scale_feature_window,
)


def _fake_training_blocks():
    training = {}
    for service_index, service in enumerate(evaluator.SERVICES):
        features = sorted(
            f"{service}_{suffix}" for suffix in FEATURE_SUFFIXES
        )
        base = np.arange(160, dtype=np.float32).reshape(40, 4)
        training[service] = {
            "features": features,
            "train_raw_blocks": [base + service_index],
            "calibration_raw_blocks": [base + service_index + 10],
            "experiment_count": 125,
        }
    return training, 1


@pytest.fixture
def exported_bundle(tmp_path, monkeypatch):
    artifact_dir = tmp_path / "live_gru_rca"
    monkeypatch.setattr(exporter, "ARTIFACT_DIR", artifact_dir)
    monkeypatch.setattr(
        exporter,
        "_experiment_folders",
        lambda: [None] * exporter.EXPECTED_EXPERIMENTS,
    )
    monkeypatch.setattr(
        exporter,
        "_load_training_blocks",
        lambda folders: _fake_training_blocks(),
    )
    monkeypatch.setattr(
        exporter.evaluator,
        "train_autoencoder",
        lambda windows, input_size: evaluator.GRUAutoencoder(
            input_size=input_size
        ),
    )
    exporter.main()
    return artifact_dir


def test_exported_bundle_loads_with_verified_readiness(exported_bundle):
    analyzer = LiveGruRcaAnalyzer(artifact_dir=exported_bundle)

    assert set(analyzer.models) == set(evaluator.SERVICES)
    assert all(
        model["metadata"]["feature_compatibility"]["status"] == "verified"
        for model in analyzer.models.values()
    )
    assert all(
        model["feature_thresholds"] == {}
        for model in analyzer.models.values()
    )
    manifest = json.loads(
        (exported_bundle / "manifest.json").read_text(encoding="utf-8")
    )
    query_keys = sorted(set(FEATURE_QUERY_KEYS.values()))
    assert manifest["prometheus_queries"] == {
        key: prometheus_queries[key] for key in query_keys
    }
    assert manifest["prometheus_freshness_queries"] == {
        key: FRESHNESS_QUERIES[key] for key in query_keys
    }


def test_live_baseline_calibration_persists_and_loads(exported_bundle):
    scores = {
        service: [0.01, 0.02]
        for service in evaluator.SERVICES
    }
    feature_residuals = {
        service: {
            f"{service}_{suffix}": [1.0, 2.0]
            for suffix in FEATURE_SUFFIXES
        }
        for service in evaluator.SERVICES
    }
    baselines = threshold_calibrator.calculate_baseline_statistics(
        scores,
        feature_residuals,
    )
    calibrated_at = threshold_calibrator.persist_baselines(
        exported_bundle,
        baselines,
    )

    loaded_models = load_model_artifacts(exported_bundle)
    assert all(
        loaded_models[service]["threshold"] == pytest.approx(0.465)
        for service in evaluator.SERVICES
    )
    assert all(
        set(loaded_models[service]["feature_means"])
        == {f"{service}_{suffix}" for suffix in FEATURE_SUFFIXES}
        for service in evaluator.SERVICES
    )
    assert all(
        value == pytest.approx(3.0)
        for model in loaded_models.values()
        for value in model["feature_thresholds"].values()
    )
    assert all(
        loaded_models[service]["healthy_mean"] == pytest.approx(0.015)
        and loaded_models[service]["healthy_std"] == pytest.approx(0.15)
        and loaded_models[service]["z_threshold"] == pytest.approx(3.0)
        for service in evaluator.SERVICES
    )

    manifest = json.loads(
        (exported_bundle / "manifest.json").read_text(encoding="utf-8")
    )
    assert (
        manifest["threshold_calibration"]["calibrated_at_utc"]
        == calibrated_at
    )
    for service in evaluator.SERVICES:
        entry = manifest["artifacts"][service]
        metadata_path = exported_bundle / entry["metadata"]
        metadata_bytes = metadata_path.read_bytes()
        metadata = json.loads(metadata_bytes)
        assert entry["metadata_sha256"] == hashlib.sha256(
            metadata_bytes
        ).hexdigest()
        assert metadata["threshold"] == pytest.approx(0.465)
        assert metadata["live_threshold_calibration"]["samples"] == 2
        assert metadata["healthy_mean"] == pytest.approx(0.015)
        assert metadata["healthy_std"] == pytest.approx(0.15)
        assert metadata["feature_means"] == {
            f"{service}_{suffix}": pytest.approx(1.5)
            for suffix in FEATURE_SUFFIXES
        }
        assert metadata["feature_stds"] == {
            f"{service}_{suffix}": pytest.approx(0.5)
            for suffix in FEATURE_SUFFIXES
        }
        assert metadata["z_threshold"] == pytest.approx(3.0)


def test_live_threshold_calibration_requires_all_services_ready():
    payload = {
        "services": [
            {
                "service": service,
                "status": "ready",
                "samples_available": evaluator.SEQ_LEN,
                "anomaly_score": 0.1,
                "top_metrics": [
                    {
                        "metric": f"{service}_{suffix}",
                        "mse_residual": 0.1,
                    }
                    for suffix in FEATURE_SUFFIXES
                ],
            }
            for service in evaluator.SERVICES
        ],
    }
    assert set(threshold_calibrator._extract_ready_scores(payload)) == set(
        evaluator.SERVICES
    )

    payload["services"][0]["status"] = "missing_metrics"
    with pytest.raises(ValueError, match="is not ready"):
        threshold_calibrator._extract_ready_scores(payload)


def test_live_baseline_calibration_applies_sigma_floor():
    scores = {
        service: [0.0, 0.01]
        for service in evaluator.SERVICES
    }
    residuals = {
        service: {
            f"{service}_{suffix}": [0.0, 0.01]
            for suffix in FEATURE_SUFFIXES
        }
        for service in evaluator.SERVICES
    }

    baselines = threshold_calibrator.calculate_baseline_statistics(
        scores,
        residuals,
    )

    assert all(
        baseline["healthy_std"] == pytest.approx(0.15)
        and all(
            std == pytest.approx(0.15)
            for std in baseline["feature_stds"].values()
        )
        for baseline in baselines.values()
    )


def test_live_feature_threshold_triggers_anomaly_and_severity(
    exported_bundle,
    monkeypatch,
):
    analyzer = LiveGruRcaAnalyzer(artifact_dir=exported_bundle)
    service = "adservice"
    model_data = analyzer.models[service]
    model_data["threshold"] = 100.0
    model_data["healthy_mean"] = 0.1
    model_data["healthy_std"] = 0.15
    model_data["feature_means"] = {
        feature: 0.0 for feature in model_data["features"]
    }
    model_data["feature_stds"] = {
        feature: 0.5 for feature in model_data["features"]
    }
    model_data["z_threshold"] = 3.0
    features = model_data["features"]
    cpu_index = features.index("adservice_cpu")
    residuals = np.zeros((1, len(features)), dtype=np.float32)
    residuals[0, cpu_index] = 2.0
    monkeypatch.setattr(
        evaluator,
        "calculate_residuals",
        lambda model, windows: (
            residuals,
            np.asarray([residuals.mean(axis=1)[0]], dtype=np.float32),
        ),
    )
    analyzer._windows[service].extend([
        {
            "timestamp": float(index),
            "values": np.zeros(len(features), dtype=np.float32),
            "source_timestamps": [float(index)] * len(features),
        }
        for index in range(evaluator.SEQ_LEN)
    ])

    result = analyzer._score_ready_services({
        service: {"status": "ready"},
    })[service]

    assert result["anomaly_score"] == pytest.approx(0.5)
    assert result["is_anomaly"] is True
    assert result["severity_ratio"] == pytest.approx(4.0 / 3.0)


def test_live_scoring_falls_back_to_legacy_threshold(
    exported_bundle,
    monkeypatch,
):
    analyzer = LiveGruRcaAnalyzer(artifact_dir=exported_bundle)
    service = "adservice"
    model_data = analyzer.models[service]
    model_data["threshold"] = 1.0
    features = model_data["features"]
    monkeypatch.setattr(
        evaluator,
        "calculate_residuals",
        lambda model, windows: (
            np.ones((1, len(features)), dtype=np.float32) * 2.0,
            np.asarray([2.0], dtype=np.float32),
        ),
    )
    analyzer._windows[service].extend([
        {
            "timestamp": float(index),
            "values": np.zeros(len(features), dtype=np.float32),
            "source_timestamps": [float(index)] * len(features),
        }
        for index in range(evaluator.SEQ_LEN)
    ])

    result = analyzer._score_ready_services({
        service: {"status": "ready"},
    })[service]

    assert result["is_anomaly"] is True
    assert result["severity_ratio"] == pytest.approx(2.0)


@pytest.mark.parametrize(
    "experiment",
    ["re1ob_adservice_cpu_1", "re1ob_adservice_delay_1"],
)
def test_real_parquet_window_has_scaling_and_inference_parity(
    exported_bundle,
    experiment,
):
    case_dir = evaluator.DATASET_DIR / experiment
    data = pd.read_parquet(case_dir / "metrics.parquet").sort_values("time")
    normalized, features = exporter._normalize_service_features(
        data,
        "adservice",
        case_dir,
    )
    injection_time = int(
        (case_dir / "inject_time.txt").read_text(encoding="utf-8").strip()
    )
    service = "adservice"
    assert features == sorted(
        f"{service}_{suffix}" for suffix in FEATURE_SUFFIXES
    )
    if experiment == "re1ob_adservice_delay_1":
        pd.testing.assert_series_equal(
            normalized["adservice_latency"],
            data["adservice_latency-90"],
            check_names=False,
        )
        pd.testing.assert_series_equal(
            normalized["adservice_load"],
            data["adservice_workload"],
            check_names=False,
        )
    baseline = normalized.loc[normalized["time"] < injection_time].head(
        evaluator.SEQ_LEN
    )
    raw_window = evaluator.clean_features(baseline, features)
    assert raw_window.shape == (evaluator.SEQ_LEN, len(features))

    analyzer = LiveGruRcaAnalyzer(artifact_dir=exported_bundle)
    model_data = analyzer.models[service]
    evaluator_scaled = (
        (raw_window - model_data["scaler_mean"])
        / model_data["scaler_scale"]
    ).astype(np.float32)
    live_scaled = scale_feature_window(raw_window, model_data)
    np.testing.assert_allclose(live_scaled, evaluator_scaled, atol=1e-6)

    expected_residuals, expected_scores = evaluator.calculate_residuals(
        model_data["model"],
        np.expand_dims(evaluator_scaled, axis=0),
    )
    analyzer._windows[service].extend([
        {
            "timestamp": float(index),
            "values": raw_window[index],
            "source_timestamps": [float(index)] * len(features),
        }
        for index in range(evaluator.SEQ_LEN)
    ])
    results = analyzer._score_ready_services({
        service: {"status": "ready"},
    })

    assert results[service]["anomaly_score"] == pytest.approx(
        float(expected_scores[0]),
        abs=1e-6,
    )
    actual_by_feature = {
        item["metric"]: item["mse_residual"]
        for item in results[service]["top_metrics"]
    }
    expected_by_feature = dict(zip(features, expected_residuals[0]))
    for feature in features:
        assert actual_by_feature[feature] == pytest.approx(
            float(expected_by_feature[feature]),
            abs=1e-6,
        )


def _range_payload(label_key, label, values):
    return {
        "status": "success",
        "data": {
            "resultType": "matrix",
            "result": [{
                "metric": {label_key: label},
                "values": values,
            }],
        },
    }


def _make_history(
    analyzer,
    start,
    stale_feature_timestamp=None,
    source_timestamp=None,
    stale_age_seconds=91.0,
):
    service = "adservice"
    alias_for_label = {
        "container_name": "ad",
        "service_name": "ad",
    }
    history = {}
    for query_key in set(FEATURE_QUERY_KEYS.values()):
        label_key = LABEL_KEYS[query_key]
        value_samples = []
        freshness_samples = []
        for index in range(evaluator.SEQ_LEN):
            timestamp = float(start + index)
            freshness_value = (
                source_timestamp
                if source_timestamp is not None
                else timestamp
            )
            if (
                stale_feature_timestamp is not None
                and query_key == stale_feature_timestamp[0]
                and index == stale_feature_timestamp[1]
            ):
                freshness_value -= stale_age_seconds
            freshness_samples.append([timestamp, str(freshness_value)])

            if query_key == "cpu_utilization":
                value = 42.7
                if index != 4:
                    value_samples.append([timestamp, str(value)])
            elif query_key == "p95_latency":
                if index == 0:
                    value_samples.append([timestamp, "0.00485"])
            elif query_key == "request_rate":
                value_samples.append([
                    timestamp,
                    "100" if index == 0 else "0",
                ])
            elif query_key == "memory_usage_bytes":
                value_samples.append([timestamp, "39190528"])

        for kind, samples in (
            ("value", value_samples),
            ("freshness", freshness_samples),
        ):
            payload = _range_payload(
                label_key,
                alias_for_label[label_key],
                samples,
            )
            result = payload["data"]["result"]
            parsed = analyzer._parse_series(result, query_key, kind)
            history[(kind, query_key)] = parsed
    return history


def test_prometheus_units_idle_fill_and_single_gap_forward_fill(
    exported_bundle,
):
    assert "* 100" not in prometheus_queries["cpu_utilization"]
    assert "max by (container_name)" in prometheus_queries["cpu_utilization"]
    assert "/ 1000" in prometheus_queries["p95_latency"]
    assert "* 60" in prometheus_queries["request_rate"]
    for service in ("adservice", "checkoutservice"):
        otel_service = "ad" if service == "adservice" else "checkout"
        latency_query = SERVICE_METRIC_QUERIES["p95_latency"][service]
        load_query = SERVICE_METRIC_QUERIES["request_rate"][service]
        assert "rpc_server_duration_milliseconds_bucket" in latency_query
        assert "rpc_server_duration_milliseconds_count" in load_query
        assert f'service_name="{otel_service}"' in latency_query
        assert f'service_name="{otel_service}"' in load_query
        assert 'rpc_service!="grpc.health.v1.Health"' in latency_query
        assert 'rpc_service!="grpc.health.v1.Health"' in load_query
        assert "[5s]" in latency_query
        assert "[5s]" in load_query

    product_latency = SERVICE_METRIC_QUERIES["p95_latency"][
        "productcatalogservice"
    ]
    assert "rpc_server_call_duration_seconds_bucket" in product_latency
    assert 'service_name="product-catalog"' in product_latency
    assert "[5s]" in product_latency
    assert "/ 1000" not in product_latency
    product_load = SERVICE_METRIC_QUERIES["request_rate"][
        "productcatalogservice"
    ]
    assert "rpc_server_call_duration_seconds_count" in product_load
    assert 'service_name="product-catalog"' in product_load
    assert "[5s]" in product_load

    for service in ("cartservice", "currencyservice"):
        latency_query = SERVICE_METRIC_QUERIES["p95_latency"][service]
        load_query = SERVICE_METRIC_QUERIES["request_rate"][service]
        assert "traces_span_metrics_duration_milliseconds_bucket" in (
            latency_query
        )
        assert "traces_span_metrics_calls_total" in load_query
        assert "[2m]" in latency_query
        assert "[2m]" in load_query
        otel_service = "cart" if service == "cartservice" else "currency"
        assert f'service_name="{otel_service}"' in latency_query
        assert f'service_name="{otel_service}"' in load_query

    assert "container_memory_usage_total_bytes" in prometheus_queries[
        "memory_usage_bytes"
    ]
    assert "rpc_server_duration_milliseconds_count" in (
        SERVICE_FRESHNESS_QUERIES["request_rate"]["adservice"]
    )
    assert "rpc_server_call_duration_seconds_count" in (
        SERVICE_FRESHNESS_QUERIES["request_rate"]["productcatalogservice"]
    )
    assert "traces_span_metrics_calls_total" in (
        SERVICE_FRESHNESS_QUERIES["request_rate"]["cartservice"]
    )
    assert "traces_span_metrics_duration_milliseconds_count" in (
        SERVICE_FRESHNESS_QUERIES["p95_latency"]["currencyservice"]
    )
    for service, otel_service in (
        ("adservice", "ad"),
        ("checkoutservice", "checkout"),
        ("productcatalogservice", "product-catalog"),
    ):
        for feature in ("request_rate", "p95_latency"):
            assert f'service_name="{otel_service}"' in (
                SERVICE_FRESHNESS_QUERIES[feature][service]
            )
    for service, otel_service in (
        ("cartservice", "cart"),
        ("currencyservice", "currency"),
    ):
        for feature in ("request_rate", "p95_latency"):
            query = SERVICE_FRESHNESS_QUERIES[feature][service]
            assert f'service_name="{otel_service}"' in query
            assert 'span_kind=~"Server|SPAN_KIND_SERVER"' in query

    analyzer = LiveGruRcaAnalyzer(artifact_dir=exported_bundle)
    start = 100
    history = _make_history(analyzer, start)
    statuses = analyzer._append_history(
        end_timestamp=start + evaluator.SEQ_LEN - 1,
        start_timestamp=start,
        history=history,
    )

    service = "adservice"
    assert statuses[service]["status"] == "ready"
    assert statuses[service]["samples_available"] == evaluator.SEQ_LEN
    window = list(analyzer._windows[service])
    feature_index = {
        feature: index
        for index, feature in enumerate(analyzer.models[service]["features"])
    }
    assert window[4]["values"][feature_index["adservice_cpu"]] == pytest.approx(
        42.7
    )
    assert all(
        sample["values"][feature_index["adservice_latency"]] == 0
        for sample in window[1:]
    )
    assert window[0]["values"][
        feature_index["adservice_latency"]
    ] == pytest.approx(0.00485)
    assert all(
        sample["values"][feature_index["adservice_load"]] == 0
        for sample in window[1:]
    )
    assert window[0]["values"][
        feature_index["adservice_load"]
    ] == pytest.approx(100.0)
    assert window[-1]["values"][feature_index["adservice_mem"]] == 39190528


@pytest.mark.parametrize(
    ("live_name", "service"),
    [
        ("ad", "adservice"),
        ("cart", "cartservice"),
        ("checkout", "checkoutservice"),
        ("currency", "currencyservice"),
        ("product-catalog", "productcatalogservice"),
    ],
)
def test_short_prometheus_service_names_resolve(live_name, service):
    assert _canonical_service(live_name) == service


def test_prometheus_freshness_rejects_sample_91_seconds_old(exported_bundle):
    analyzer = LiveGruRcaAnalyzer(artifact_dir=exported_bundle)
    start = 200
    history = _make_history(
        analyzer,
        start,
        stale_feature_timestamp=("memory_usage_bytes", 9),
        stale_age_seconds=91.0,
    )

    statuses = analyzer._append_history(
        end_timestamp=start + evaluator.SEQ_LEN - 1,
        start_timestamp=start,
        history=history,
    )

    assert statuses["adservice"]["status"] == "stale_metrics"
    assert "adservice_mem" in statuses["adservice"]["stale_features"]


def test_fifteen_second_scrape_samples_fill_ten_step_window(exported_bundle):
    analyzer = LiveGruRcaAnalyzer(artifact_dir=exported_bundle)
    start = 300
    history = _make_history(
        analyzer,
        start,
        source_timestamp=start - 5,
    )

    statuses = analyzer._append_history(
        end_timestamp=start + evaluator.SEQ_LEN - 1,
        start_timestamp=start,
        history=history,
    )

    assert statuses["adservice"]["status"] == "ready"
    assert statuses["adservice"]["samples_available"] == evaluator.SEQ_LEN
