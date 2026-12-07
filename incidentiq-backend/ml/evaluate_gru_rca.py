from pathlib import Path
import json
import re
import random
import time

import numpy as np
import pandas as pd
import networkx as nx
import torch
import torch.nn as nn

from sklearn.preprocessing import StandardScaler


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = BASE_DIR / "datasets" / "rcaeval"
RESULT_DIR = BASE_DIR / "ml" / "results"

RESULT_DIR.mkdir(parents=True, exist_ok=True)

SEQ_LEN = 10
HIDDEN_SIZE = 32
NUM_LAYERS = 2
EPOCHS = 10
BATCH_SIZE = 128
LEARNING_RATE = 0.001

TRAIN_RATIO = 0.60
CALIBRATION_RATIO = 0.20
THRESHOLD_PERCENTILE = 95

RANDOM_STATE = 42
DEVICE = torch.device("cpu")

# Online Boutique services represented in the selected RE1-OB data.
SERVICES = [
    "adservice",
    "cartservice",
    "checkoutservice",
    "currencyservice",
    "productcatalogservice",
]

FAULT_TYPES = ["cpu", "mem", "disk", "delay", "loss"]

random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)

# Keep CPU execution predictable.
torch.set_num_threads(1)


# ============================================================
# ONLINE BOUTIQUE DEPENDENCY GRAPH
# ============================================================

def build_dependency_graph():
    """
    Edges represent caller -> callee.

    For root-cause ranking, we reverse these edges because a
    downstream failure can propagate to its upstream callers.
    """

    graph = nx.DiGraph()

    graph.add_nodes_from([
        "frontend",
        "adservice",
        "cartservice",
        "checkoutservice",
        "currencyservice",
        "productcatalogservice",
        "recommendationservice",
        "shippingservice",
        "paymentservice",
        "emailservice",
        "redis-cart",
    ])

    dependencies = [
        ("frontend", "adservice"),
        ("frontend", "cartservice"),
        ("frontend", "checkoutservice"),
        ("frontend", "currencyservice"),
        ("frontend", "productcatalogservice"),
        ("frontend", "recommendationservice"),
        ("frontend", "shippingservice"),

        ("checkoutservice", "cartservice"),
        ("checkoutservice", "currencyservice"),
        ("checkoutservice", "shippingservice"),
        ("checkoutservice", "paymentservice"),
        ("checkoutservice", "emailservice"),

        ("cartservice", "redis-cart"),
        ("recommendationservice", "productcatalogservice"),
    ]

    graph.add_edges_from(dependencies)

    return graph


DEPENDENCY_GRAPH = build_dependency_graph()
PROPAGATION_GRAPH = DEPENDENCY_GRAPH.reverse(copy=True)


# ============================================================
# GRU AUTOENCODER
# ============================================================

class GRUAutoencoder(nn.Module):

    def __init__(
        self,
        input_size,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
    ):
        super().__init__()

        self.encoder = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )

        self.decoder = nn.GRU(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )

        self.output_layer = nn.Linear(
            hidden_size,
            input_size,
        )

    def forward(self, x):

        batch_size = x.size(0)
        sequence_length = x.size(1)

        _, hidden = self.encoder(x)

        # Repeat the final encoder representation over the
        # complete reconstruction window.
        latent = hidden[-1].unsqueeze(1)

        decoder_input = latent.repeat(
            1,
            sequence_length,
            1,
        )

        decoded, _ = self.decoder(decoder_input)

        reconstructed = self.output_layer(decoded)

        return reconstructed


# ============================================================
# DATA HELPERS
# ============================================================

def make_windows(data, seq_len=SEQ_LEN):

    if len(data) < seq_len:
        return np.empty(
            (0, seq_len, data.shape[1]),
            dtype=np.float32,
        )

    return np.stack([
        data[i:i + seq_len]
        for i in range(len(data) - seq_len + 1)
    ]).astype(np.float32)


def get_service_columns(df, service):

    prefix = service + "_"

    columns = [
        col for col in df.columns
        if col.startswith(prefix)
        and col != "time"
        and pd.api.types.is_numeric_dtype(df[col])
    ]

    return sorted(columns)


def clean_features(df, columns):

    features = (
        df[columns]
        .replace([np.inf, -np.inf], np.nan)
        .ffill()
        .fillna(0)
    )

    return features.to_numpy(dtype=np.float32)


def parse_experiment(folder):

    """
    Example:
    re1ob_adservice_cpu_1

    Returns:
    service = adservice
    fault = cpu
    """

    match = re.match(
        r"re1ob_(.+)_(cpu|mem|disk|delay|loss)_(\d+)$",
        folder.name,
    )

    if not match:
        return None

    service = match.group(1)
    fault = match.group(2)

    if service not in SERVICES:
        return None

    return service, fault


# ============================================================
# MODEL TRAINING AND SCORING
# ============================================================

def train_autoencoder(train_windows, input_size):

    model = GRUAutoencoder(
        input_size=input_size,
    ).to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    criterion = nn.MSELoss()

    tensor_data = torch.from_numpy(
        train_windows
    ).to(DEVICE)

    model.train()

    for epoch in range(EPOCHS):

        permutation = torch.randperm(
            len(tensor_data)
        )

        for start in range(
            0,
            len(tensor_data),
            BATCH_SIZE,
        ):

            indices = permutation[
                start:start + BATCH_SIZE
            ]

            batch = tensor_data[indices]

            optimizer.zero_grad()

            reconstructed = model(batch)

            loss = criterion(
                reconstructed,
                batch,
            )

            loss.backward()

            optimizer.step()

    return model


def calculate_residuals(model, windows):

    """
    Score the final timestep of every window.

    Returns:
        residual_matrix: (number_of_windows, number_of_features)
        anomaly_scores:  (number_of_windows,)
    """

    if len(windows) == 0:
        return (
            np.empty((0, 0), dtype=np.float32),
            np.empty(0, dtype=np.float32),
        )

    model.eval()

    residual_batches = []

    with torch.no_grad():

        for start in range(0, len(windows), BATCH_SIZE):

            batch = torch.from_numpy(
                windows[start:start + BATCH_SIZE]
            ).to(DEVICE)

            reconstructed = model(batch)

            actual_last = batch[:, -1, :]
            predicted_last = reconstructed[:, -1, :]

            residual = (
                actual_last - predicted_last
            ) ** 2

            residual_batches.append(
                residual.cpu().numpy()
            )

    residual_matrix = np.concatenate(
        residual_batches,
        axis=0,
    )

    anomaly_scores = residual_matrix.mean(axis=1)

    return residual_matrix, anomaly_scores


# ============================================================
# PER-SERVICE EVALUATION
# ============================================================

def evaluate_service(
    df,
    service,
    injection_time,
):

    columns = get_service_columns(df, service)

    if not columns:
        return None

    normal_mask = df["time"] < injection_time
    faulty_mask = df["time"] >= injection_time

    normal_df = df.loc[normal_mask].copy()
    faulty_df = df.loc[faulty_mask].copy()

    if len(normal_df) < SEQ_LEN * 4:
        return None

    if len(faulty_df) == 0:
        return None

    train_end = int(len(normal_df) * TRAIN_RATIO)
    calibration_end = int(
        len(normal_df) * (TRAIN_RATIO + CALIBRATION_RATIO)
    )

    train_df = normal_df.iloc[:train_end]
    calibration_df = normal_df.iloc[train_end:calibration_end]
    normal_test_df = normal_df.iloc[calibration_end:]

    if len(train_df) < SEQ_LEN:
        return None

    if len(calibration_df) < SEQ_LEN:
        return None

    if len(normal_test_df) < SEQ_LEN:
        return None

    if len(faulty_df) < SEQ_LEN:
        return None

    train_raw = clean_features(
        train_df,
        columns,
    )

    calibration_raw = clean_features(
        calibration_df,
        columns,
    )

    normal_test_raw = clean_features(
        normal_test_df,
        columns,
    )

    faulty_raw = clean_features(
        faulty_df,
        columns,
    )

    # Fit the scaler ONLY on normal training data.
    scaler = StandardScaler()

    train_scaled = scaler.fit_transform(
        train_raw
    ).astype(np.float32)

    calibration_scaled = scaler.transform(
        calibration_raw
    ).astype(np.float32)

    normal_test_scaled = scaler.transform(
        normal_test_raw
    ).astype(np.float32)

    faulty_scaled = scaler.transform(
        faulty_raw
    ).astype(np.float32)

    train_windows = make_windows(
        train_scaled
    )

    calibration_windows = make_windows(
        calibration_scaled
    )

    normal_test_windows = make_windows(
        normal_test_scaled
    )

    faulty_windows = make_windows(
        faulty_scaled
    )

    if (
        len(train_windows) == 0
        or len(calibration_windows) == 0
        or len(normal_test_windows) == 0
        or len(faulty_windows) == 0
    ):
        return None

    model = train_autoencoder(
        train_windows,
        input_size=len(columns),
    )

    # Calibration data is used only to set the anomaly threshold.
    _, calibration_scores = (
        calculate_residuals(
            model,
            calibration_windows,
        )
    )

    threshold = float(
        np.percentile(
            calibration_scores,
            THRESHOLD_PERCENTILE,
        )
    )

    _, normal_test_scores = calculate_residuals(
        model,
        normal_test_windows,
    )

    faulty_residuals, faulty_scores = (
        calculate_residuals(
            model,
            faulty_windows,
        )
    )

    normal_test_predictions = normal_test_scores > threshold

    faulty_predictions = (
        faulty_scores > threshold
    )

    false_positives = int(normal_test_predictions.sum())

    detected = int(
        faulty_predictions.sum()
    )

    fpr = (
        false_positives / len(normal_test_scores)
        if len(normal_test_scores)
        else 0.0
    )

    detection_rate = (
        detected / len(faulty_scores)
        if len(faulty_scores)
        else 0.0
    )

    true_positives = detected
    false_negatives = len(faulty_predictions) - true_positives
    combined_false_positives = false_positives
    precision = (
        true_positives / (true_positives + combined_false_positives)
        if true_positives + combined_false_positives
        else 0.0
    )
    recall = (
        true_positives / (true_positives + false_negatives)
        if true_positives + false_negatives
        else 0.0
    )
    f1_score = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    anomalous_indices = np.flatnonzero(
        faulty_predictions
    )

    onset_step = (
        int(anomalous_indices[0] + SEQ_LEN - 1)
        if len(anomalous_indices)
        else None
    )

    onset_timestamp = (
        int(faulty_df.iloc[onset_step]["time"])
        if onset_step is not None
        else None
    )

    detection_delay_seconds = (
        float(onset_timestamp - injection_time)
        if onset_timestamp is not None
        else None
    )

    mean_fault_score = (
        float(faulty_scores.mean())
        if len(faulty_scores)
        else 0.0
    )

    severity_ratio = (
        mean_fault_score / max(threshold, 1e-8)
    )

    # Feature-level residuals averaged over post-injection
    # windows. These are squared errors in standardized units.
    metric_residuals = {
        column: float(
            faulty_residuals[:, index].mean()
        )
        for index, column in enumerate(columns)
    }

    top_metrics = sorted(
        metric_residuals.items(),
        key=lambda item: item[1],
        reverse=True,
    )

    return {
        "service": service,
        "features": columns,
        "threshold": threshold,
        "fpr": float(fpr),
        "detection_rate": float(detection_rate),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1_score),
        "onset_step": onset_step,
        "onset_timestamp": onset_timestamp,
        "detection_delay_steps": onset_step,
        "detection_delay_seconds": detection_delay_seconds,
        "severity_ratio": float(severity_ratio),
        "mean_anomaly_score": mean_fault_score,
        "metric_residuals": metric_residuals,
        "top_metrics": [
            {
                "metric": metric,
                "mse_residual": residual,
            }
            for metric, residual in top_metrics[:5]
        ],
        "calibration_windows": len(calibration_scores),
        "normal_test_windows": len(normal_test_scores),
        "faulty_windows": len(faulty_scores),
    }


# ============================================================
# ROOT-CAUSE RANKING
# ============================================================

def rank_root_causes(service_results):

    """
    Create anomaly-based personalization weights.

    High severity and early onset receive greater weight.

    PageRank runs on the reversed dependency graph:
    callee -> caller.

    This is a ranking heuristic, not causal proof.
    """

    available = {
        service: result
        for service, result in service_results.items()
        if result is not None
    }

    if not available:
        return []

    raw_weights = {}

    for service, result in available.items():

        severity = max(
            0.0,
            result["severity_ratio"],
        )

        onset = result["onset_step"]

        if onset is None:
            early_factor = 0.0
        else:
            early_factor = 1.0 / (1.0 + onset)

        raw_weights[service] = (
            severity * early_factor
        )

    total = sum(raw_weights.values())

    if total <= 0:
        raw_weights = {
            service: 1.0
            for service in available
        }
        total = len(raw_weights)

    personalization = {
        service: weight / total
        for service, weight in raw_weights.items()
    }

        # Run PageRank on the FULL dependency graph.
    # Intermediate services must remain available for propagation.
    graph = PROPAGATION_GRAPH.copy()

    # Personalization is applied only to services with GRU evidence.
    pagerank_scores = nx.pagerank(
        graph,
        alpha=0.85,
        personalization=personalization,
        max_iter=200,
        tol=1e-8,
    )

    # Rank only the five services evaluated by GRU.
    ranked = sorted(
        available.keys(),
        key=lambda service: pagerank_scores.get(
            service,
            0.0,
        ),
        reverse=True,
    )

    return [
        {
            "rank": rank + 1,
            "service": service,
            "pagerank_score": float(
                pagerank_scores[service]
            ),
            "personalization_weight": float(
                personalization[service]
            ),
            "severity_ratio": available[service][
                "severity_ratio"
            ],
            "onset_step": available[service][
                "onset_step"
            ],
            "detection_rate": available[service][
                "detection_rate"
            ],
            "fpr": available[service]["fpr"],
            "top_metrics": available[service][
                "top_metrics"
            ],
        }
        for rank, service in enumerate(ranked)
    ]


# ============================================================
# RCA METRICS
# ============================================================

def calculate_case_metrics(ranked_services, true_service):

    ranking = [
        item["service"]
        for item in ranked_services
    ]

    if true_service not in ranking:
        rank = None
    else:
        rank = ranking.index(true_service) + 1

    ac1 = int(rank == 1)
    ac3 = int(rank is not None and rank <= 3)

    # Avg@5 is defined here as reciprocal rank at 5.
    avg5 = (
        1.0 / rank
        if rank is not None and rank <= 5
        else 0.0
    )

    return {
        "true_service": true_service,
        "true_service_rank": rank,
        "AC@1": ac1,
        "AC@3": ac3,
        "Avg@5": avg5,
    }


# ============================================================
# EXPERIMENT RUNNER
# ============================================================

def evaluate_experiment(folder):

    parsed = parse_experiment(folder)

    if parsed is None:
        return None

    true_service, fault = parsed

    metrics_file = folder / "metrics.parquet"
    injection_file = folder / "inject_time.txt"

    if not metrics_file.exists() or not injection_file.exists():
        return None

    df = pd.read_parquet(metrics_file)

    if "time" not in df.columns:
        print(f"SKIPPED {folder.name}: missing time column")
        return None

    injection_time = int(
        injection_file.read_text().strip()
    )

    df = (
        df.sort_values("time")
        .reset_index(drop=True)
    )

    service_results = {}

    for service in SERVICES:

        try:
            result = evaluate_service(
                df,
                service,
                injection_time,
            )

            if result is not None:
                service_results[service] = result

        except Exception as exc:
            print(
                f"  SERVICE ERROR {service}: {exc}"
            )

    ranked_services = rank_root_causes(
        service_results
    )

    case_metrics = calculate_case_metrics(
        ranked_services,
        true_service,
    )

    ground_truth_result = service_results.get(true_service)
    stage1_audit = {
        "row_type": "experiment",
        "experiment": folder.name,
        "fault_category": fault,
        "ground_truth_service": true_service,
        "status": (
            "evaluated"
            if ground_truth_result is not None
            else "ground_truth_service_unavailable"
        ),
        "experiments": 1,
        "threshold": (
            ground_truth_result["threshold"]
            if ground_truth_result is not None
            else None
        ),
        "independent_normal_fpr": (
            ground_truth_result["fpr"]
            if ground_truth_result is not None
            else None
        ),
        "precision": (
            ground_truth_result["precision"]
            if ground_truth_result is not None
            else None
        ),
        "recall": (
            ground_truth_result["recall"]
            if ground_truth_result is not None
            else None
        ),
        "f1_score": (
            ground_truth_result["f1_score"]
            if ground_truth_result is not None
            else None
        ),
        "detection_delay_steps": (
            ground_truth_result["detection_delay_steps"]
            if ground_truth_result is not None
            else None
        ),
        "detection_delay_seconds": (
            ground_truth_result["detection_delay_seconds"]
            if ground_truth_result is not None
            else None
        ),
        "calibration_windows": (
            ground_truth_result["calibration_windows"]
            if ground_truth_result is not None
            else None
        ),
        "normal_test_windows": (
            ground_truth_result["normal_test_windows"]
            if ground_truth_result is not None
            else None
        ),
        "faulty_windows": (
            ground_truth_result["faulty_windows"]
            if ground_truth_result is not None
            else None
        ),
    }

    evidence = {
        "experiment": folder.name,
        "fault_type": fault,
        "ground_truth_service": true_service,
        "injection_timestamp": injection_time,
        "ranking_method": (
            "Personalized PageRank on reversed "
            "Online Boutique dependency graph"
        ),
        "stage1_service_evidence": service_results,
        "stage1_ground_truth_audit": stage1_audit,
        "top3_suspects": ranked_services[:3],
        "evaluation": case_metrics,
    }

    return {
        "experiment": folder.name,
        "fault": fault,
        "true_service": true_service,
        "true_service_rank": case_metrics[
            "true_service_rank"
        ],
        "AC@1": case_metrics["AC@1"],
        "AC@3": case_metrics["AC@3"],
        "Avg@5": case_metrics["Avg@5"],
        "services_evaluated": len(service_results),
        "top1_prediction": (
            ranked_services[0]["service"]
            if ranked_services
            else None
        ),
        "stage1_audit": stage1_audit,
        "evidence": evidence,
    }


# ============================================================
# MAIN
# ============================================================

def main():

    start_time = time.time()

    folders = sorted(
        folder
        for folder in DATASET_DIR.glob("re1ob_*")
        if folder.is_dir()
        and (folder / "metrics.parquet").exists()
        and (folder / "inject_time.txt").exists()
    )

    print("=" * 65)
    print("INCIDENTIQ - GRU AUTOENCODER + GRAPH-BASED RCA")
    print("=" * 65)

    print("Dataset:", DATASET_DIR)
    print("Experiments found:", len(folders))
    print("Device:", DEVICE)
    print("Sequence length:", SEQ_LEN)
    print("Hidden size:", HIDDEN_SIZE)
    print("Epochs:", EPOCHS)
    print()

    case_results = []
    stage1_audit_rows = []
    evidence_payload = []

    for index, folder in enumerate(folders, start=1):

        print(
            f"[{index}/{len(folders)}] {folder.name}"
        )

        try:
            result = evaluate_experiment(folder)

            if result is None:
                print("  SKIPPED")
                continue

            case_results.append({
                key: value
                for key, value in result.items()
                if key not in {"evidence", "stage1_audit"}
            })

            stage1_audit_rows.append(
                result["stage1_audit"]
            )

            evidence_payload.append(
                result["evidence"]
            )

            print(
                f"  Ground truth: {result['true_service']}"
            )

            print(
                f"  Top-1: {result['top1_prediction']}"
            )

            print(
                f"  Rank: {result['true_service_rank']}"
            )

            print(
                f"  AC@1={result['AC@1']} "
                f"AC@3={result['AC@3']} "
                f"Avg@5={result['Avg@5']:.3f}"
            )

        except Exception as exc:
            print(
                f"  EXPERIMENT ERROR: {exc}"
            )

    audit_columns = [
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
    audit_df = pd.DataFrame(
        stage1_audit_rows,
        columns=audit_columns,
    )
    evaluated_audit = audit_df[
        audit_df["status"] == "evaluated"
    ]
    audit_summary_rows = []

    for fault_category, group in evaluated_audit.groupby(
        "fault_category"
    ):
        summary_row = {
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
            summary_row[column] = pd.to_numeric(
                group[column],
                errors="coerce",
            ).mean()

        audit_summary_rows.append(summary_row)

    audit_output = RESULT_DIR / "stage1_audit.csv"
    pd.DataFrame(
        stage1_audit_rows + audit_summary_rows,
        columns=audit_columns,
    ).to_csv(audit_output, index=False)
    print("Saved Stage 1 audit:", audit_output)

    if not case_results:
        print("\nNo experiments were successfully evaluated.")
        return

    cases_df = pd.DataFrame(case_results)

    # Per-experiment results.
    case_output = (
        RESULT_DIR / "gru_rca_case_results.csv"
    )

    if case_output.exists():
        print("Preserving existing result:", case_output)
    else:
        cases_df.to_csv(
            case_output,
            index=False,
        )

    # Aggregate by fault type.
    summary = cases_df.groupby("fault").agg(
        experiments=("experiment", "count"),
        AC_at_1=("AC@1", "mean"),
        AC_at_3=("AC@3", "mean"),
        Avg_at_5=("Avg@5", "mean"),
    ).reset_index()

    # Overall macro averages.
    overall = pd.DataFrame([{
        "fault": "overall",
        "experiments": len(cases_df),
        "AC_at_1": cases_df["AC@1"].mean(),
        "AC_at_3": cases_df["AC@3"].mean(),
        "Avg_at_5": cases_df["Avg@5"].mean(),
    }])

    summary = pd.concat(
        [summary, overall],
        ignore_index=True,
    )

    summary_output = (
        RESULT_DIR / "gru_rca_summary.csv"
    )

    if summary_output.exists():
        print("Preserving existing result:", summary_output)
    else:
        summary.to_csv(
            summary_output,
            index=False,
        )

    # Top-3 evidence for every successfully evaluated case.
    evidence_output = (
        RESULT_DIR / "gru_rca_evidence.json"
    )

    if evidence_output.exists():
        print("Preserving existing result:", evidence_output)
    else:
        with evidence_output.open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                {
                    "project": "IncidentIQ",
                    "model": "Per-service GRU Autoencoder",
                    "dataset": "RCAEval RE1-OB",
                    "configuration": {
                        "sequence_length": SEQ_LEN,
                        "hidden_size": HIDDEN_SIZE,
                        "num_layers": NUM_LAYERS,
                        "epochs": EPOCHS,
                        "training_ratio": TRAIN_RATIO,
                        "calibration_ratio": CALIBRATION_RATIO,
                        "calibration_threshold_percentile": (
                            THRESHOLD_PERCENTILE
                        ),
                    },
                    "ranking": (
                        "Personalized PageRank on reversed "
                        "Online Boutique dependency graph"
                    ),
                    "avg_at_5_definition": (
                        "Reciprocal rank of ground-truth service "
                        "when rank <= 5, otherwise zero"
                    ),
                    "cases": evidence_payload,
                },
                file,
                indent=2,
            )

    elapsed = time.time() - start_time

    print("\n" + "=" * 65)
    print("FINAL RESULTS")
    print("=" * 65)

    print(
        summary.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\nSuccessfully evaluated:", len(cases_df))
    print("Elapsed time:", f"{elapsed:.2f} seconds")

    print("\nSaved files:")
    print(audit_output)
    print(case_output)
    print(summary_output)
    print(evidence_output)


if __name__ == "__main__":
    main()