from pathlib import Path
import pandas as pd
from sklearn.ensemble import IsolationForest

DATASET_DIR = Path("datasets/rcaeval")
RESULT_DIR = Path("ml/results")
RESULT_DIR.mkdir(parents=True, exist_ok=True)

FAULT_METRICS = {
    "cpu": ["cpu"],
    "mem": ["mem"],
    "delay": ["latency-90"],
    "disk": ["workload", "latency-90", "error"],
    "loss": ["workload", "latency-90", "error"],
}

CONTAMINATION = 0.01
RANDOM_STATE = 42


def get_features(df, service, fault):
    suffixes = FAULT_METRICS[fault]

    columns = [
        col for col in df.columns
        if any(col.endswith("_" + suffix) for suffix in suffixes)
    ]

    if fault in ("cpu", "mem"):
        target = f"{service}_{FAULT_METRICS[fault][0]}"
        if target not in df.columns:
            raise ValueError(f"Missing expected feature: {target}")
        columns = [target]

    if not columns:
        raise ValueError(f"No features found for {fault}")

    return df[columns].replace([float("inf"), float("-inf")], pd.NA).fillna(0)


def evaluate_case(folder):
    parts = folder.name.split("_")
    service = "_".join(parts[1:-2])
    fault = parts[-2]

    if fault not in FAULT_METRICS:
        return None

    df = pd.read_parquet(folder / "metrics.parquet")
    injection_time = int((folder / "inject_time.txt").read_text().strip())

    normal_mask = df["time"] < injection_time
    faulty_mask = df["time"] >= injection_time

    if not normal_mask.any() or not faulty_mask.any():
        return None

    features = get_features(df, service, fault)

    normal = features.loc[normal_mask]
    faulty = features.loc[faulty_mask]

    model = IsolationForest(
        n_estimators=200,
        contamination=CONTAMINATION,
        random_state=RANDOM_STATE,
    )
    model.fit(normal)

    normal_predictions = model.predict(normal)
    faulty_predictions = model.predict(faulty)

    false_positives = int((normal_predictions == -1).sum())
    detected = int((faulty_predictions == -1).sum())

    return {
        "experiment": folder.name,
        "service": service,
        "fault": fault,
        "features": ", ".join(features.columns),
        "normal_rows": len(normal),
        "faulty_rows": len(faulty),
        "false_positives": false_positives,
        "false_positive_rate": false_positives / len(normal),
        "detected": detected,
        "detection_rate": detected / len(faulty),
    }


def main():
    results = []

    folders = sorted(
        p for p in DATASET_DIR.glob("re1ob_*")
        if p.is_dir() and (p / "metrics.parquet").exists()
    )

    for folder in folders:
        try:
            result = evaluate_case(folder)
            if result:
                results.append(result)
                print(
                    f"{result['experiment']}: "
                    f"detection={result['detection_rate']:.2%}, "
                    f"false positives={result['false_positive_rate']:.2%}"
                )
        except Exception as exc:
            print(f"SKIPPED {folder.name}: {exc}")

    if not results:
        print("No experiments were evaluated.")
        return

    report = pd.DataFrame(results)
    output = RESULT_DIR / "isolation_forest_results.csv"
    report.to_csv(output, index=False)

    print("\n========== OVERALL RESULTS ==========")
    print("Experiments evaluated:", len(report))
    print("\nBy fault type:")
    print(
        report.groupby("fault").agg(
            experiments=("experiment", "count"),
            mean_detection_rate=("detection_rate", "mean"),
            mean_false_positive_rate=("false_positive_rate", "mean"),
        ).to_string()
    )

    print("\nOverall mean detection rate:",
          f"{report['detection_rate'].mean():.2%}")
    print("Overall mean false-positive rate:",
          f"{report['false_positive_rate'].mean():.2%}")
    print("\nCSV saved to:", output)


if __name__ == "__main__":
    main()
