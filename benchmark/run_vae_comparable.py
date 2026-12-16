"""Run the VAE with the same test split and normal-training cap as the baselines."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model.anomaly_detection_model import AnomalyDetection
from benchmark.benchmark_common import DATASETS, PROTOCOL, _fingerprint
from src.applications.IoT.preprocessing import Preprocessing as PreprocessCICIoT
from src.applications.linux.preprocessing_linux import Preprocessing as PreprocessLinux
from src.applications.windows.preprocessing_windows import Preprocessing as PreprocessWindows


LINUX_CALIBRATION_EXCLUSIONS = {"scanning", "password", "xss", "mitm"}


def _calibration_row_count(ad, fraction, type_data, anomaly_ratio, exclusions):
    x_available, y_available = ad._get_holdout_eval_data()
    _, _, y_calibration, _ = train_test_split(
        x_available,
        y_available,
        test_size=1 - fraction,
        stratify=y_available,
        random_state=42,
    )
    if type_data is not None and exclusions:
        calibration_types = type_data.loc[y_calibration.index]
        keep = ~calibration_types.astype(str).str.lower().isin(
            exclusions
        )
        y_calibration = y_calibration.loc[keep]
    if anomaly_ratio is None:
        return len(y_calibration)
    normal_count = int((y_calibration == 0).sum())
    anomaly_count = int((y_calibration == 1).sum())
    return normal_count + min(anomaly_count, int(normal_count * anomaly_ratio))


def _run_dataset(dataset, max_train_samples, epochs, patience, sample_size):
    started = perf_counter()
    metadata = {}
    if dataset == "windows":
        X_dev, X_normal_dev, y_dev, dim, type_dev, X_test, y_test, type_test = (
            PreprocessWindows(str(DATASETS[dataset]))
        )
        latent_dim = 10
        calibration_fraction = 0.20
        anomaly_ratio = 10
        exclusions = None
    elif dataset == "linux":
        X_dev, X_normal_dev, y_dev, dim, type_dev, X_test, y_test, type_test = (
            PreprocessLinux(
                str(DATASETS[dataset]),
                n_features=15,
                feature_selection="rf_importance",
                random_state=42,
            )
        )
        latent_dim = 7
        calibration_fraction = 0.20
        anomaly_ratio = 2
        exclusions = LINUX_CALIBRATION_EXCLUSIONS
    else:
        (
            X_dev,
            X_normal_dev,
            y_dev,
            dim,
            type_dev,
            X_test,
            y_test,
            type_test,
            metadata,
        ) = PreprocessCICIoT(
            DATASETS[dataset],
            sample_size=sample_size,
            random_state=42,
            return_metadata=True,
        )
        latent_dim = 8
        calibration_fraction = 0.15
        anomaly_ratio = None
        exclusions = None

    detector = AnomalyDetection(
        X_dev, X_normal_dev, y_dev, dim, latent_dim, type=type_dev
    )
    model = detector.train(
        epochs=epochs,
        patience=patience,
        max_train_samples=max_train_samples,
    )

    original_X, original_y = detector.X, detector.y
    if exclusions:
        keep = ~type_dev.astype(str).str.lower().isin(exclusions)
        detector.X = original_X.loc[keep]
        detector.y = original_y.loc[keep]

    calibration_rows = _calibration_row_count(
        detector, calibration_fraction, type_dev, anomaly_ratio, exclusions
    )
    threshold, _, _ = detector.calibrate_threshold_pr(
        model,
        calibration_fraction=calibration_fraction,
        metric="f_beta" if dataset == "ciciot" else "macro_f1",
        beta=2,
        min_precision=0.999 if dataset == "ciciot" else None,
        anomaly_ratio=anomaly_ratio,
        random_state=42,
        plot_path=None,
    )
    detector.X, detector.y = original_X, original_y
    predictions, scores = detector.test(
        model, threshold, X_eval=X_test, y_eval=y_test
    )

    y_true = np.asarray(y_test, dtype=np.int8)
    predictions = np.asarray(predictions, dtype=np.int8)
    scores = np.asarray(scores, dtype=np.float64)
    test_ids = X_test.index.to_numpy(dtype=np.int64)
    sample_ids = np.sort(
        np.concatenate(
            (
                X_dev.index.to_numpy(dtype=np.int64),
                X_test.index.to_numpy(dtype=np.int64),
            )
        )
    )
    rows_sampled = int(metadata.get("rows_sampled", len(sample_ids)))
    result = {
        "protocol": PROTOCOL,
        "model": "VAE",
        "dataset": dataset,
        "seed": 42,
        "sample_fingerprint": metadata.get(
            "sample_fingerprint", _fingerprint(sample_ids)
        ),
        "test_fingerprint": metadata.get(
            "test_fingerprint", _fingerprint(test_ids)
        ),
        "normal_training_fingerprint": _fingerprint(
            detector.train_normal_idx.to_numpy(dtype=np.int64)
        ),
        "tuning_fingerprint": "",
        "calibration_fingerprint": "",
        "rows_scanned": metadata.get("rows_scanned", rows_sampled),
        "rows_sampled": rows_sampled,
        "normal_training_rows": len(detector.train_normal_idx),
        "tuning_rows": 0,
        "calibration_rows": calibration_rows,
        "test_rows": len(y_true),
        "normal_test_rows": int(np.count_nonzero(y_true == 0)),
        "anomaly_test_rows": int(np.count_nonzero(y_true == 1)),
        "features": dim,
        "selected_params": json.dumps(
            {
                "latent_dim": latent_dim,
                "epochs": epochs,
                "patience": patience,
                "max_train_samples": max_train_samples,
            },
            sort_keys=True,
        ),
        "tuning_macro_f1": "",
        "threshold_policy": (
            "f_beta=2,min_precision=0.999"
            if dataset == "ciciot"
            else f"macro_f1; anomaly_ratio={anomaly_ratio}"
        ),
        "threshold_macro_f1": threshold,
        "accuracy": accuracy_score(y_true, predictions),
        "precision_anomaly": precision_score(y_true, predictions, zero_division=0),
        "recall_anomaly": recall_score(y_true, predictions, zero_division=0),
        "f1_anomaly": f1_score(y_true, predictions, zero_division=0),
        "macro_f1": f1_score(y_true, predictions, average="macro", zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_true, predictions),
        "roc_auc": roc_auc_score(y_true, scores),
        "pr_auc": average_precision_score(y_true, scores),
        "elapsed_seconds": round(perf_counter() - started, 2),
    }

    output = Path(__file__).resolve().parent / "results" / "vae_comparable_results.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    row = pd.DataFrame([result])
    if output.exists():
        previous = pd.read_csv(output)
        same_run = (
            (previous["dataset"] == dataset)
            & (previous["seed"] == 42)
            & (previous["sample_fingerprint"] == result["sample_fingerprint"])
        )
        row = pd.concat((previous.loc[~same_run], row), ignore_index=True)
    row.to_csv(output, index=False)
    print(json.dumps(result, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("all", *DATASETS), default="all")
    parser.add_argument("--sample-size", type=int, default=5_000_000)
    parser.add_argument("--max-train-samples", type=int, default=5_000)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--patience", type=int, default=20)
    args = parser.parse_args()
    if args.sample_size < 1 or args.max_train_samples < 1:
        raise ValueError("sample-size e max-train-samples devono essere positivi.")
    if args.epochs < 1 or args.patience < 1:
        raise ValueError("epochs e patience devono essere positivi.")
    datasets = list(DATASETS) if args.dataset == "all" else [args.dataset]
    for dataset in datasets:
        _run_dataset(
            dataset,
            args.max_train_samples,
            args.epochs,
            args.patience,
            args.sample_size,
        )


if __name__ == "__main__":
    main()
