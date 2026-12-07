from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

import evaluate_gru_rca as evaluator


OUTPUT_DIR = evaluator.RESULT_DIR / "stage1_diagnostics"
EXPECTED_EXPERIMENTS = 125
FEATURE_AUDIT_EXPERIMENT = "re1ob_productcatalogservice_mem_5"
REFERENCE_MEM5_THRESHOLD = 55258.8
SPLITS = ("training", "calibration", "held_out_normal", "post_injection")


def summarize_scores(scores):
    scores = np.asarray(scores, dtype=np.float64)

    return {
        "windows": int(scores.size),
        "mean": float(np.mean(scores)),
        "median": float(np.median(scores)),
        "std": float(np.std(scores, ddof=1)) if scores.size > 1 else np.nan,
        "p95": float(np.percentile(scores, 95)),
        "p99": float(np.percentile(scores, 99)),
    }


def benjamini_hochberg(p_values):
    p_values = np.asarray(p_values, dtype=np.float64)
    if not p_values.size:
        return p_values

    order = np.argsort(p_values)
    ranked = p_values[order] * p_values.size / np.arange(
        1,
        p_values.size + 1,
    )
    adjusted = np.minimum.accumulate(ranked[::-1])[::-1]
    result = np.empty_like(adjusted)
    result[order] = np.minimum(adjusted, 1.0)
    return result


def summarize_intervals(experiment, timestamps):
    intervals = np.diff(np.asarray(timestamps, dtype=np.float64))
    if not intervals.size:
        return {
            "experiment": experiment,
            "interval_count": 0,
            "modal_interval_seconds": np.nan,
            "minimum_seconds": np.nan,
            "median_seconds": np.nan,
            "maximum_seconds": np.nan,
            "irregular_interval_count": 0,
        }, []

    values, counts = np.unique(intervals, return_counts=True)
    nominal_interval = float(values[np.argmax(counts)])
    irregular_indices = np.flatnonzero(intervals != nominal_interval)
    row = {
        "experiment": experiment,
        "interval_count": int(intervals.size),
        "modal_interval_seconds": nominal_interval,
        "minimum_seconds": float(intervals.min()),
        "median_seconds": float(np.median(intervals)),
        "maximum_seconds": float(intervals.max()),
        "irregular_interval_count": int(irregular_indices.size),
    }
    irregular_rows = [
        {
            "experiment": experiment,
            "interval_index": int(index),
            "timestamp_before": float(timestamps[index]),
            "timestamp_after": float(timestamps[index + 1]),
            "interval_seconds": float(intervals[index]),
            "modal_interval_seconds": nominal_interval,
        }
        for index in irregular_indices
    ]
    return row, irregular_rows


def evaluate_service_diagnostics(
    df,
    experiment,
    fault_type,
    ground_truth_service,
    service,
    injection_time,
):
    columns = evaluator.get_service_columns(df, service)
    if not columns:
        return None

    normal_df = df.loc[df["time"] < injection_time].copy()
    faulty_df = df.loc[df["time"] >= injection_time].copy()
    if len(normal_df) < evaluator.SEQ_LEN * 4 or len(faulty_df) == 0:
        return None

    train_end = int(len(normal_df) * evaluator.TRAIN_RATIO)
    calibration_end = int(
        len(normal_df)
        * (evaluator.TRAIN_RATIO + evaluator.CALIBRATION_RATIO)
    )
    split_frames = {
        "training": normal_df.iloc[:train_end],
        "calibration": normal_df.iloc[train_end:calibration_end],
        "held_out_normal": normal_df.iloc[calibration_end:],
        "post_injection": faulty_df,
    }
    if any(
        len(frame) < evaluator.SEQ_LEN
        for frame in split_frames.values()
    ):
        return None

    scaled = {}
    scaler = evaluator.StandardScaler()
    train_raw = evaluator.clean_features(split_frames["training"], columns)
    scaled["training"] = scaler.fit_transform(train_raw).astype(np.float32)
    for split in SPLITS[1:]:
        raw = evaluator.clean_features(split_frames[split], columns)
        scaled[split] = scaler.transform(raw).astype(np.float32)

    windows = {
        split: evaluator.make_windows(values)
        for split, values in scaled.items()
    }
    if any(not len(split_windows) for split_windows in windows.values()):
        return None

    model = evaluator.train_autoencoder(
        windows["training"],
        input_size=len(columns),
    )

    # Keep the evaluator's inference order; the extra training-set pass is read-only.
    residuals = {}
    scores = {}
    residuals["calibration"], scores["calibration"] = (
        evaluator.calculate_residuals(model, windows["calibration"])
    )
    threshold = float(
        np.percentile(scores["calibration"], evaluator.THRESHOLD_PERCENTILE)
    )
    residuals["held_out_normal"], scores["held_out_normal"] = (
        evaluator.calculate_residuals(model, windows["held_out_normal"])
    )
    residuals["post_injection"], scores["post_injection"] = (
        evaluator.calculate_residuals(model, windows["post_injection"])
    )
    residuals["training"], scores["training"] = evaluator.calculate_residuals(
        model,
        windows["training"],
    )

    identity = {
        "experiment": experiment,
        "fault_type": fault_type,
        "ground_truth_service": ground_truth_service,
        "service": service,
        "is_ground_truth_service": service == ground_truth_service,
    }
    distribution_rows = []
    for split in SPLITS:
        distribution_rows.append({
            **identity,
            "split": split,
            **summarize_scores(scores[split]),
            "calibration_threshold_p95": threshold,
        })

    calibration_inference_scores = scores["calibration"][
        ::evaluator.SEQ_LEN
    ]
    normal_inference_scores = scores["held_out_normal"][
        ::evaluator.SEQ_LEN
    ]
    drift_test = mannwhitneyu(
        normal_inference_scores,
        calibration_inference_scores,
        alternative="greater",
        method="auto",
    )
    calibration_median = float(np.median(scores["calibration"]))
    test_median = float(np.median(scores["held_out_normal"]))
    drift_row = {
        **identity,
        "calibration_windows": len(scores["calibration"]),
        "held_out_normal_windows": len(scores["held_out_normal"]),
        "calibration_inference_windows": len(
            calibration_inference_scores
        ),
        "held_out_normal_inference_windows": len(
            normal_inference_scores
        ),
        "calibration_median": calibration_median,
        "held_out_normal_median": test_median,
        "median_shift": test_median - calibration_median,
        "median_ratio": (
            test_median / calibration_median
            if calibration_median != 0
            else np.nan
        ),
        "calibration_p95": float(
            np.percentile(scores["calibration"], 95)
        ),
        "held_out_normal_p95": float(
            np.percentile(scores["held_out_normal"], 95)
        ),
        "mann_whitney_u": float(drift_test.statistic),
        "p_value_one_sided": float(drift_test.pvalue),
    }

    feature_rows = []
    if experiment == FEATURE_AUDIT_EXPERIMENT:
        for split in SPLITS:
            feature_means = residuals[split].mean(axis=0)
            total_mean_error = float(feature_means.sum())
            for index, feature in enumerate(columns):
                feature_scores = residuals[split][:, index]
                feature_rows.append({
                    **identity,
                    "split": split,
                    "feature": feature,
                    "mean_squared_error": float(feature_means[index]),
                    "median_squared_error": float(
                        np.median(feature_scores)
                    ),
                    "std_squared_error": (
                        float(np.std(feature_scores, ddof=1))
                        if feature_scores.size > 1
                        else np.nan
                    ),
                    "p95_squared_error": float(
                        np.percentile(feature_scores, 95)
                    ),
                    "p99_squared_error": float(
                        np.percentile(feature_scores, 99)
                    ),
                    "share_of_mean_window_error": (
                        float(feature_means[index] / total_mean_error)
                        if total_mean_error
                        else np.nan
                    ),
                })

    return {
        "distribution_rows": distribution_rows,
        "drift_row": drift_row,
        "feature_rows": feature_rows,
        "threshold": threshold,
    }


def main():
    started = time.time()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    folders = sorted(
        folder
        for folder in evaluator.DATASET_DIR.glob("re1ob_*")
        if folder.is_dir()
        and (folder / "metrics.parquet").exists()
        and (folder / "inject_time.txt").exists()
    )
    if len(folders) != EXPECTED_EXPERIMENTS:
        print(
            f"WARNING: expected {EXPECTED_EXPERIMENTS} experiments, "
            f"found {len(folders)}"
        )

    distribution_rows = []
    drift_rows = []
    feature_rows = []
    interval_rows = []
    irregular_interval_rows = []
    errors = []
    timestamp_deltas = []
    mem5_threshold = None

    print("DIAGNOSTIC RERUN — NOT AN INDEPENDENT NEW BENCHMARK")
    print(f"Experiments: {len(folders)}; output: {OUTPUT_DIR}")

    # Importing the evaluator sets the seed once. Preserve its sorted experiment
    # order and per-experiment service order without reseeding in this loop.
    for experiment_index, folder in enumerate(folders, start=1):
        print(f"[{experiment_index}/{len(folders)}] {folder.name}")
        parsed = evaluator.parse_experiment(folder)
        if parsed is None:
            errors.append({
                "experiment": folder.name,
                "service": "",
                "error": "Experiment folder name did not parse",
            })
            continue

        ground_truth_service, fault_type = parsed
        try:
            df = pd.read_parquet(folder / "metrics.parquet")
            if "time" not in df.columns:
                errors.append({
                    "experiment": folder.name,
                    "service": "",
                    "error": "Missing time column",
                })
                continue
            injection_time = int(
                (folder / "inject_time.txt").read_text().strip()
            )
            df = df.sort_values("time").reset_index(drop=True)
            timestamps = df["time"].to_numpy(dtype=np.float64)
            interval_row, irregular_rows = summarize_intervals(
                folder.name,
                timestamps,
            )
            interval_rows.append(interval_row)
            irregular_interval_rows.extend(irregular_rows)
            timestamp_deltas.extend(
                np.diff(timestamps).astype(float).tolist()
            )
        except Exception as exc:
            errors.append({
                "experiment": folder.name,
                "service": "",
                "error": f"{type(exc).__name__}: {exc}",
            })
            continue

        # Match evaluate_experiment(): train each available service in this order.
        for service in evaluator.SERVICES:
            try:
                result = evaluate_service_diagnostics(
                    df,
                    folder.name,
                    fault_type,
                    ground_truth_service,
                    service,
                    injection_time,
                )
                if result is None:
                    continue
                distribution_rows.extend(result["distribution_rows"])
                drift_rows.append(result["drift_row"])
                feature_rows.extend(result["feature_rows"])
                if (
                    folder.name == FEATURE_AUDIT_EXPERIMENT
                    and service == ground_truth_service
                ):
                    mem5_threshold = result["threshold"]
            except Exception as exc:
                errors.append({
                    "experiment": folder.name,
                    "service": service,
                    "error": f"{type(exc).__name__}: {exc}",
                })
                print(f"  SERVICE ERROR {service}: {exc}")

    drift_df = pd.DataFrame(drift_rows)
    if not drift_df.empty:
        drift_df["q_value_bh"] = benjamini_hochberg(
            drift_df["p_value_one_sided"].to_numpy()
        )
        drift_df["significant_upward_shift"] = (
            (drift_df["held_out_normal_median"] > drift_df["calibration_median"])
            & (drift_df["q_value_bh"] < 0.05)
        )

    distribution_path = OUTPUT_DIR / "score_distributions.csv"
    drift_path = OUTPUT_DIR / "normal_drift_significance.csv"
    feature_path = OUTPUT_DIR / "mem5_feature_contributions.csv"
    interval_summary_path = OUTPUT_DIR / "timestamp_interval_summary.csv"
    interval_experiments_path = OUTPUT_DIR / "timestamp_intervals_by_experiment.csv"
    irregular_intervals_path = OUTPUT_DIR / "irregular_timestamp_intervals.csv"
    errors_path = OUTPUT_DIR / "diagnostic_errors.csv"
    report_path = OUTPUT_DIR / "diagnostic_report.txt"

    pd.DataFrame(distribution_rows).to_csv(distribution_path, index=False)
    drift_df.to_csv(drift_path, index=False)
    pd.DataFrame(feature_rows).sort_values(
        ["split", "mean_squared_error"],
        ascending=[True, False],
    ).to_csv(feature_path, index=False)
    pd.DataFrame(interval_rows).to_csv(
        interval_experiments_path,
        index=False,
    )
    pd.DataFrame(irregular_interval_rows).to_csv(
        irregular_intervals_path,
        index=False,
    )
    pd.DataFrame(errors, columns=["experiment", "service", "error"]).to_csv(
        errors_path,
        index=False,
    )

    if timestamp_deltas:
        deltas = np.asarray(timestamp_deltas, dtype=np.float64)
        interval_summary = {
            "experiment_count": len(interval_rows),
            "interval_count": int(deltas.size),
            "minimum_seconds": float(deltas.min()),
            "median_seconds": float(np.median(deltas)),
            "maximum_seconds": float(deltas.max()),
            "irregular_interval_count": int(
                sum(row["irregular_interval_count"] for row in interval_rows)
            ),
            "irregular_definition": (
                "Interval differs from that experiment's modal interval"
            ),
        }
    else:
        interval_summary = {
            "experiment_count": 0,
            "interval_count": 0,
            "minimum_seconds": np.nan,
            "median_seconds": np.nan,
            "maximum_seconds": np.nan,
            "irregular_interval_count": 0,
            "irregular_definition": (
                "Interval differs from that experiment's modal interval"
            ),
        }
    pd.DataFrame([interval_summary]).to_csv(
        interval_summary_path,
        index=False,
    )

    significant = (
        drift_df[drift_df["significant_upward_shift"]]
        if not drift_df.empty
        else drift_df
    )
    mem5_features = pd.DataFrame(feature_rows)
    if not mem5_features.empty:
        post_features = mem5_features[
            mem5_features["split"] == "post_injection"
        ].sort_values("mean_squared_error", ascending=False)
        calibration_features = mem5_features[
            mem5_features["split"] == "calibration"
        ].sort_values("mean_squared_error", ascending=False)
    else:
        post_features = calibration_features = mem5_features

    lines = [
        "STAGE 1 DRIFT AUDIT — DIAGNOSTIC RERUN",
        "This is a diagnostic rerun, not an independent new benchmark.",
        f"Experiments discovered: {len(folders)}",
        f"Service evaluations with scores: {len(drift_df)}",
        f"Significant upward normal-test shifts (BH q < 0.05): {len(significant)}",
        f"Service/experiment errors: {len(errors)}",
        "",
        "Timestamp intervals (seconds):",
        (
            f"  min={interval_summary['minimum_seconds']}, "
            f"median={interval_summary['median_seconds']}, "
            f"max={interval_summary['maximum_seconds']}, "
            f"irregular={interval_summary['irregular_interval_count']}"
        ),
        f"  Irregular means deviation from each experiment's modal interval.",
        "",
        f"{FEATURE_AUDIT_EXPERIMENT}:",
        f"  Diagnostic calibration P95 threshold: {mem5_threshold}",
        f"  Previously reported threshold: {REFERENCE_MEM5_THRESHOLD}",
    ]
    if not post_features.empty:
        lines.append("  Largest post-injection feature contributions:")
        for row in post_features.head(10).itertuples():
            lines.append(
                f"    {row.feature}: mean squared error "
                f"{row.mean_squared_error:.8g} "
                f"({row.share_of_mean_window_error:.2%} of mean score)"
            )
    if not calibration_features.empty:
        lines.append("  Largest calibration feature contributions:")
        for row in calibration_features.head(10).itertuples():
            lines.append(
                f"    {row.feature}: mean squared error "
                f"{row.mean_squared_error:.8g} "
                f"({row.share_of_mean_window_error:.2%} of mean score)"
            )
    lines.extend([
        "",
        "Scores are mean squared standardized residuals at each window's final timestep.",
        "Training scores are in-sample; held-out normal scores are compared with calibration.",
        "Mann-Whitney tests use every 10th window to reduce overlap dependence; p-values use Benjamini-Hochberg correction.",
        f"Runtime seconds: {time.time() - started:.1f}",
        "",
    ])
    if not significant.empty:
        lines.extend([
            "Largest significant upward shifts by median ratio:",
            *[
                (
                    f"  {row.experiment}/{row.service}: "
                    f"median ratio={row.median_ratio:.4g}, "
                    f"BH q={row.q_value_bh:.4g}"
                )
                for row in significant.sort_values(
                    "median_ratio",
                    ascending=False,
                ).head(10).itertuples()
            ],
            "",
        ])
    lines.extend([
        "Generated files:",
        *[
            f"  {path}"
            for path in (
                distribution_path,
                drift_path,
                feature_path,
                interval_summary_path,
                interval_experiments_path,
                irregular_intervals_path,
                errors_path,
                report_path,
            )
        ],
    ])
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
