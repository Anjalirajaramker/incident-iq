from __future__ import annotations

import hashlib
import importlib
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import evaluate_gru_rca as evaluator


OUTPUT_DIR = (
    Path(__file__).resolve().parent
    / "results"
    / "final_benchmark_60_20_20"
)
DIAGNOSTICS_DIR = OUTPUT_DIR / "stage1_diagnostics"
EXPECTED_EXPERIMENTS = 125
HISTORICAL_METRICS = {
    "AC@1": 0.824,
    "AC@3": 0.968,
    "MRR@5": 0.8952,
}
STAGE1_AUDIT_COLUMNS = [
    "run_id",
    "row_type",
    "experiment",
    "fault_category",
    "ground_truth_service",
    "status",
    "experiments",
    "threshold",
    "independent_normal_fpr",
    "precision",
    "recall",
    "f1_score",
    "detection_delay_steps",
    "detection_delay_seconds",
    "calibration_windows",
    "normal_test_windows",
    "faulty_windows",
]
STAGE2_CASE_COLUMNS = [
    "run_id",
    "experiment",
    "fault",
    "true_service",
    "true_service_rank",
    "AC@1",
    "AC@3",
    "MRR@5",
    "services_evaluated",
    "top1_prediction",
]
DIAGNOSTIC_CSVS = [
    "score_distributions.csv",
    "normal_drift_significance.csv",
    "mem5_feature_contributions.csv",
    "timestamp_interval_summary.csv",
    "timestamp_intervals_by_experiment.csv",
    "irregular_timestamp_intervals.csv",
    "diagnostic_errors.csv",
]
DIAGNOSTIC_EMPTY_COLUMNS = {
    "irregular_timestamp_intervals.csv": [
        "experiment",
        "interval_index",
        "timestamp_before",
        "timestamp_after",
        "interval_seconds",
        "modal_interval_seconds",
    ],
}


def reset_random_state():
    random.seed(evaluator.RANDOM_STATE)
    np.random.seed(evaluator.RANDOM_STATE)
    torch.manual_seed(evaluator.RANDOM_STATE)
    torch.set_num_threads(1)


def current_configuration():
    return {
        "expected_experiments": EXPECTED_EXPERIMENTS,
        "services": list(evaluator.SERVICES),
        "fault_types": list(evaluator.FAULT_TYPES),
        "sequence_length": evaluator.SEQ_LEN,
        "hidden_size": evaluator.HIDDEN_SIZE,
        "num_layers": evaluator.NUM_LAYERS,
        "epochs": evaluator.EPOCHS,
        "batch_size": evaluator.BATCH_SIZE,
        "learning_rate": evaluator.LEARNING_RATE,
        "train_ratio": evaluator.TRAIN_RATIO,
        "calibration_ratio": evaluator.CALIBRATION_RATIO,
        "held_out_normal_ratio": (
            1.0 - evaluator.TRAIN_RATIO - evaluator.CALIBRATION_RATIO
        ),
        "threshold_percentile": evaluator.THRESHOLD_PERCENTILE,
        "random_state": evaluator.RANDOM_STATE,
        "device": str(evaluator.DEVICE),
        "metric": "MRR@5",
        "mrr_at_5_definition": (
            "Reciprocal rank of the ground-truth service when rank <= 5; "
            "otherwise zero."
        ),
        "historical_comparison": HISTORICAL_METRICS,
    }


def expected_metric_values(rank):
    return {
        "AC@1": int(rank == 1),
        "AC@3": int(rank is not None and rank <= 3),
        "MRR@5": (
            1.0 / rank
            if rank is not None and rank <= 5
            else 0.0
        ),
    }


def build_stage1_audit(stage1_rows, run_id):
    audit = pd.DataFrame(stage1_rows, columns=STAGE1_AUDIT_COLUMNS[1:])
    evaluated = audit[audit["status"] == "evaluated"]
    summaries = []

    for fault_category, group in evaluated.groupby("fault_category"):
        row = {
            "run_id": run_id,
            "row_type": "fault_category",
            "fault_category": fault_category,
            "status": "summary",
            "experiments": len(group),
        }
        for column in (
            "threshold",
            "independent_normal_fpr",
            "precision",
            "recall",
            "f1_score",
            "detection_delay_steps",
            "detection_delay_seconds",
            "calibration_windows",
            "normal_test_windows",
            "faulty_windows",
        ):
            row[column] = pd.to_numeric(
                group[column],
                errors="coerce",
            ).mean()
        summaries.append(row)

    audit.insert(0, "run_id", run_id)
    return pd.concat(
        [audit, pd.DataFrame(summaries, columns=STAGE1_AUDIT_COLUMNS)],
        ignore_index=True,
    )


def add_run_id_to_diagnostic_outputs(run_id):
    for filename in DIAGNOSTIC_CSVS:
        path = DIAGNOSTICS_DIR / filename
        if not path.exists():
            continue
        try:
            frame = pd.read_csv(path)
        except pd.errors.EmptyDataError:
            frame = pd.DataFrame(
                columns=[
                    "run_id",
                    *DIAGNOSTIC_EMPTY_COLUMNS.get(filename, []),
                ]
            )
        if "run_id" not in frame.columns:
            frame.insert(0, "run_id", run_id)
        frame.to_csv(path, index=False)

    report_path = DIAGNOSTICS_DIR / "diagnostic_report.txt"
    if report_path.exists():
        report = report_path.read_text(encoding="utf-8")
        report_path.write_text(
            f"Run ID: {run_id}\n{report}",
            encoding="utf-8",
        )


def write_json(path, payload):
    path.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_run(
    run_id,
    folders,
    parsed_experiments,
    case_rows,
    evidence_cases,
    stage1_rows,
    errors,
    config,
):
    expected_service_evaluations = (
        EXPECTED_EXPERIMENTS * len(evaluator.SERVICES)
    )
    expected_fault_distribution = {
        fault: EXPECTED_EXPERIMENTS // len(evaluator.FAULT_TYPES)
        for fault in evaluator.FAULT_TYPES
    }
    fault_distribution = {
        fault: sum(row["fault"] == fault for row in case_rows)
        for fault in evaluator.FAULT_TYPES
    }
    service_evaluations = sum(
        row["services_evaluated"] for row in case_rows
    )
    metric_errors = []
    for row in case_rows:
        expected = expected_metric_values(row["true_service_rank"])
        for metric, expected_value in expected.items():
            if not np.isclose(
                row[metric],
                expected_value,
                rtol=0.0,
                atol=1e-12,
            ):
                metric_errors.append(
                    f"{row['experiment']}: {metric} inconsistent "
                    f"with rank {row['true_service_rank']}"
                )

    diagnostic_errors_path = DIAGNOSTICS_DIR / "diagnostic_errors.csv"
    diagnostic_error_count = (
        len(pd.read_csv(diagnostic_errors_path))
        if diagnostic_errors_path.exists()
        else None
    )
    diagnostic_scores_path = (
        DIAGNOSTICS_DIR / "score_distributions.csv"
    )
    diagnostic_evaluations = None
    diagnostic_thresholds = {}
    if diagnostic_scores_path.exists():
        scores = pd.read_csv(diagnostic_scores_path)
        if "split" in scores and "experiment" in scores:
            calibration_scores = scores[
                scores["split"] == "calibration"
            ]
            diagnostic_evaluations = int(
                len(calibration_scores)
            )
            if {
                "is_ground_truth_service",
                "calibration_threshold_p95",
            }.issubset(calibration_scores.columns):
                ground_truth_scores = calibration_scores[
                    calibration_scores["is_ground_truth_service"]
                ]
                diagnostic_thresholds = dict(zip(
                    ground_truth_scores["experiment"],
                    ground_truth_scores["calibration_threshold_p95"],
                ))

    threshold_errors = []
    for row in stage1_rows:
        diagnostic_threshold = diagnostic_thresholds.get(row["experiment"])
        if diagnostic_threshold is None or not np.isclose(
            row["threshold"],
            diagnostic_threshold,
            rtol=1e-8,
            atol=1e-8,
        ):
            threshold_errors.append(row["experiment"])

    checks = {
        "discovered_experiment_count": len(folders),
        "parsed_experiment_count": len(parsed_experiments),
        "successful_stage2_experiment_count": len(case_rows),
        "expected_experiment_count": EXPECTED_EXPERIMENTS,
        "experiment_coverage_passed": (
            len(folders) == EXPECTED_EXPERIMENTS
            and len(parsed_experiments) == EXPECTED_EXPERIMENTS
            and len(case_rows) == EXPECTED_EXPERIMENTS
            and fault_distribution == expected_fault_distribution
        ),
        "fault_distribution": fault_distribution,
        "expected_fault_distribution": expected_fault_distribution,
        "stage2_service_evaluation_count": service_evaluations,
        "expected_service_evaluation_count": expected_service_evaluations,
        "service_evaluation_coverage_passed": (
            service_evaluations == expected_service_evaluations
        ),
        "stage1_experiment_row_count": len(stage1_rows),
        "all_ground_truth_services_evaluated": (
            len(stage1_rows) == EXPECTED_EXPERIMENTS
            and all(row["status"] == "evaluated" for row in stage1_rows)
        ),
        "metric_consistency_passed": not metric_errors,
        "metric_consistency_errors": metric_errors,
        "stage1_diagnostic_threshold_consistency_passed": (
            not threshold_errors
            and len(diagnostic_thresholds) == EXPECTED_EXPERIMENTS
        ),
        "stage1_diagnostic_threshold_mismatches": threshold_errors,
        "diagnostic_service_split_row_count": diagnostic_evaluations,
        "diagnostic_error_count": diagnostic_error_count,
        "diagnostics_passed": (
            diagnostic_error_count == 0
            and diagnostic_evaluations == expected_service_evaluations
        ),
        "configuration_passed": (
            config["train_ratio"] == 0.60
            and config["calibration_ratio"] == 0.20
            and config["held_out_normal_ratio"] == 0.20
            and config["threshold_percentile"] == 95
            and len(config["services"]) == 5
        ),
        "run_id": run_id,
    }

    actual_metrics = {
        metric: (
            float(np.mean([row[metric] for row in case_rows]))
            if case_rows
            else None
        )
        for metric in HISTORICAL_METRICS
    }
    comparisons = {
        metric: {
            "historical": historical,
            "current": actual_metrics[metric],
            "delta_percentage_points": (
                (actual_metrics[metric] - historical) * 100
                if actual_metrics[metric] is not None
                else None
            ),
        }
        for metric, historical in HISTORICAL_METRICS.items()
    }

    passed = all(
        checks[key]
        for key in (
            "experiment_coverage_passed",
            "service_evaluation_coverage_passed",
            "all_ground_truth_services_evaluated",
            "metric_consistency_passed",
            "stage1_diagnostic_threshold_consistency_passed",
            "diagnostics_passed",
            "configuration_passed",
        )
    ) and not errors

    return {
        "run_id": run_id,
        "overall_status": "passed" if passed else "failed",
        "checks": checks,
        "actual_metrics": actual_metrics,
        "historical_comparison": comparisons,
        "benchmark_errors": errors,
        "evidence_case_count": len(evidence_cases),
    }


def main():
    started = time.monotonic()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    DIAGNOSTICS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Starting final GRU RCA benchmark (run_id={run_id})", flush=True)
    print(f"Output directory: {OUTPUT_DIR}", flush=True)

    # Redirect the reused evaluator before importing its diagnostic companion.
    evaluator.RESULT_DIR = OUTPUT_DIR
    diagnostics = importlib.import_module("audit_stage1_drift")
    diagnostics.OUTPUT_DIR = DIAGNOSTICS_DIR

    config = current_configuration()
    write_json(
        OUTPUT_DIR / "run_config.json",
        {
            "run_id": run_id,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "dataset_dir": str(evaluator.DATASET_DIR),
            "output_dir": str(OUTPUT_DIR),
            "configuration": config,
        },
    )

    folders = sorted(
        folder
        for folder in evaluator.DATASET_DIR.glob("re1ob_*")
        if folder.is_dir()
        and (folder / "metrics.parquet").exists()
        and (folder / "inject_time.txt").exists()
    )
    parsed_experiments = [
        folder.name
        for folder in folders
        if evaluator.parse_experiment(folder) is not None
    ]
    print(
        f"Found {len(folders)} experiments "
        f"({len(parsed_experiments)} recognized); "
        f"expected {EXPECTED_EXPERIMENTS}.",
        flush=True,
    )

    reset_random_state()
    case_rows = []
    stage1_rows = []
    evidence_cases = []
    errors = []

    for index, folder in enumerate(folders, start=1):
        print(
            f"[Stage 2 {index}/{len(folders)}] {folder.name}: "
            "evaluating services...",
            flush=True,
        )
        try:
            result = evaluator.evaluate_experiment(folder)
            if result is None:
                errors.append({
                    "experiment": folder.name,
                    "error": "Evaluator skipped the experiment",
                })
                print("  skipped by evaluator", flush=True)
                continue

            old_metrics = result["evidence"]["evaluation"]
            rank = old_metrics["true_service_rank"]
            mrr = expected_metric_values(rank)["MRR@5"]
            if not np.isclose(
                old_metrics["Avg@5"],
                mrr,
                rtol=0.0,
                atol=1e-12,
            ):
                errors.append({
                    "experiment": folder.name,
                    "error": "Evaluator Avg@5 disagrees with reciprocal rank",
                })

            case_rows.append({
                "run_id": run_id,
                "experiment": result["experiment"],
                "fault": result["fault"],
                "true_service": result["true_service"],
                "true_service_rank": rank,
                "AC@1": old_metrics["AC@1"],
                "AC@3": old_metrics["AC@3"],
                "MRR@5": mrr,
                "services_evaluated": result["services_evaluated"],
                "top1_prediction": result["top1_prediction"],
            })

            stage1_rows.append({
                **result["stage1_audit"],
                "run_id": run_id,
            })

            evidence = result["evidence"]
            evidence["run_id"] = run_id
            evidence["evaluation"] = {
                "true_service": old_metrics["true_service"],
                "true_service_rank": rank,
                "AC@1": old_metrics["AC@1"],
                "AC@3": old_metrics["AC@3"],
                "MRR@5": mrr,
            }
            evidence_cases.append(evidence)
            print(
                f"  top-1={result['top1_prediction']}, "
                f"ground-truth rank={rank}, "
                f"AC@1={old_metrics['AC@1']}, "
                f"AC@3={old_metrics['AC@3']}, "
                f"MRR@5={mrr:.4f}, "
                f"services={result['services_evaluated']}",
                flush=True,
            )
        except Exception as exc:
            errors.append({
                "experiment": folder.name,
                "error": f"{type(exc).__name__}: {exc}",
            })
            print(
                f"  ERROR: {type(exc).__name__}: {exc}",
                flush=True,
            )

    print(
        f"Stage 2 evaluation complete: {len(case_rows)}/{EXPECTED_EXPERIMENTS} "
        "experiments; writing Stage 1/Stage 2 outputs.",
        flush=True,
    )
    cases = pd.DataFrame(case_rows, columns=STAGE2_CASE_COLUMNS)
    cases.to_csv(OUTPUT_DIR / "stage2_case_results.csv", index=False)

    if case_rows:
        grouped = cases.groupby("fault", sort=True).agg(
            experiments=("experiment", "count"),
            AC_at_1=("AC@1", "mean"),
            AC_at_3=("AC@3", "mean"),
            MRR_at_5=("MRR@5", "mean"),
        ).reset_index()
        grouped.insert(0, "run_id", run_id)
        overall = pd.DataFrame([{
            "run_id": run_id,
            "fault": "overall",
            "experiments": len(cases),
            "AC_at_1": cases["AC@1"].mean(),
            "AC_at_3": cases["AC@3"].mean(),
            "MRR_at_5": cases["MRR@5"].mean(),
        }])
        summary = pd.concat([grouped, overall], ignore_index=True)
    else:
        summary = pd.DataFrame(columns=[
            "run_id", "fault", "experiments", "AC_at_1", "AC_at_3",
            "MRR_at_5",
        ])
    summary.to_csv(OUTPUT_DIR / "stage2_summary.csv", index=False)

    stage1 = build_stage1_audit(stage1_rows, run_id)
    stage1.to_csv(OUTPUT_DIR / "stage1_audit.csv", index=False)

    write_json(
        OUTPUT_DIR / "stage2_evidence.json",
        {
            "run_id": run_id,
            "project": "IncidentIQ",
            "model": "Per-service GRU Autoencoder",
            "dataset": "RCAEval RE1-OB",
            "configuration": config,
            "ranking": (
                "Personalized PageRank on the reversed "
                "Online Boutique dependency graph"
            ),
            "metric": "MRR@5",
            "cases": evidence_cases,
        },
    )

    # Rerun the diagnostic pass with the same initial seed and sorted
    # experiment/service order so its diagnostics align with this benchmark.
    print(
        "Starting Stage 1 drift and feature diagnostics "
        "(progress is reported per experiment)...",
        flush=True,
    )
    reset_random_state()
    diagnostics.main()
    add_run_id_to_diagnostic_outputs(run_id)

    print("Validating coverage, metrics, configuration, and diagnostics...", flush=True)
    validation = validate_run(
        run_id,
        folders,
        parsed_experiments,
        case_rows,
        evidence_cases,
        stage1_rows,
        errors,
        config,
    )
    validation["elapsed_seconds"] = round(time.monotonic() - started, 3)
    validation_path = OUTPUT_DIR / "validation_report.json"
    write_json(validation_path, validation)

    generated_files = sorted(
        path for path in OUTPUT_DIR.rglob("*")
        if path.is_file()
        and path.name != "manifest.json"
    )
    manifest = {
        "run_id": run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_names": parsed_experiments,
        "experiment_count": len(parsed_experiments),
        "service_evaluation_count": sum(
            row["services_evaluated"] for row in case_rows
        ),
        "validation_status": validation["overall_status"],
        "files": [
            {
                "path": str(path.relative_to(OUTPUT_DIR)),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
            for path in generated_files
        ],
        "manifest_note": (
            "Manifest does not checksum itself; every other generated "
            "file, including the validation report, is listed."
        ),
    }
    write_json(OUTPUT_DIR / "manifest.json", manifest)

    print(
        f"Validation: {validation['overall_status'].upper()}; "
        f"runtime={validation['elapsed_seconds']:.1f}s",
        flush=True,
    )
    print(f"Validation report: {validation_path}", flush=True)
    print(f"Manifest: {OUTPUT_DIR / 'manifest.json'}", flush=True)

    if validation["overall_status"] != "passed":
        raise SystemExit(
            "Benchmark validation failed; see "
            f"{validation_path}"
        )
    print("Final benchmark completed successfully.", flush=True)


if __name__ == "__main__":
    main()
