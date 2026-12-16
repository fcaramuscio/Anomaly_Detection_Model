"""Shared, reproducible preprocessing and evaluation for anomaly baselines."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler


ROOT = Path(__file__).resolve().parent.parent
PROTOCOL = "VAE-aligned-v4: common test/training/calibration; disjoint parameter tuning"
ROW_ID = "__benchmark_row_id__"
DATASETS = {
    "windows": ROOT
    / "datasets"
    / "Train_Test_ToN_IoT"
    / "Train_Test_Windows_dataset"
    / "Train_Test_Windows_10.csv",
    "linux": ROOT
    / "datasets"
    / "Train_Test_ToN_IoT"
    / "Train_Test_Linux_dataset"
    / "Train_Test_Linux_process.csv",
    "ciciot": ROOT / "datasets" / "CICIoT" / "CICIoT.csv",
}
CICIOT_DROP_COLUMNS = {
    "Telnet",
    "SMTP",
    "IRC",
    "IGMP",
    "cwr_flag_number",
    "ece_flag_number",
    "IPv",
    "LLC",
    "DHCP",
    "SSH",
    "Number",
}


def add_common_arguments(parser: argparse.ArgumentParser, train_cap: int = 5_000) -> None:
    parser.add_argument(
        "--dataset",
        choices=("all", *DATASETS),
        default="all",
        help="Dataset da eseguire; 'all' esegue Windows, Linux e CICIoT.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        help="CSV alternativo; richiede la selezione di un solo dataset.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="CSV risultati (default: benchmark/results/<modello>_comparable_results.csv).",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=5_000_000,
        help="Massimo righe estratte uniformemente; non aumenta il training.",
    )
    parser.add_argument(
        "--chunksize",
        type=int,
        default=50_000,
        help="Righe lette per blocco durante il campionamento.",
    )
    parser.add_argument(
        "--max-train-samples",
        type=int,
        default=train_cap,
        help="Numero massimo comune di campioni normali per il fit (default: 5000).",
    )
    parser.add_argument(
        "--max-tuning-samples",
        type=int,
        default=20_000,
        help="Massimo righe etichettate usate per la selezione dei parametri.",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--pretrain-epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)


def _read_uniform_sample(
    path: Path, sample_size: int, chunksize: int, seed: int
) -> tuple[pd.DataFrame, int]:
    if sample_size < 1 or chunksize < 1:
        raise ValueError("--sample-size e --chunksize devono essere positivi.")
    if not path.is_file():
        raise FileNotFoundError(f"Dataset non trovato: {path}")

    rng = np.random.default_rng(seed)
    reservoir = pd.DataFrame()
    rows_scanned = 0

    for chunk in pd.read_csv(path, chunksize=chunksize, low_memory=False):
        if ROW_ID in chunk.columns:
            raise ValueError("Il dataset contiene una colonna riservata al benchmark.")
        start = rows_scanned
        rows_scanned += len(chunk)
        chunk[ROW_ID] = np.arange(start, rows_scanned, dtype=np.int64)

        initial_count = min(sample_size - len(reservoir), len(chunk))
        if initial_count:
            reservoir = pd.concat(
                (reservoir, chunk.iloc[:initial_count]), ignore_index=True
            )
        remaining = chunk.iloc[initial_count:]
        if not remaining.empty:
            seen_before_chunk = start + initial_count
            candidate_slots = rng.integers(
                0,
                seen_before_chunk + np.arange(1, len(remaining) + 1),
                dtype=np.int64,
            )
            replace_mask = candidate_slots < sample_size
            if replace_mask.any():
                replacement_slots = candidate_slots[replace_mask]
                replacement_rows = np.flatnonzero(replace_mask)
                last_replacements = len(replacement_slots) - 1 - np.unique(
                    replacement_slots[::-1], return_index=True
                )[1]
                reservoir.iloc[replacement_slots[last_replacements]] = (
                    remaining.iloc[replacement_rows[last_replacements]].to_numpy()
                )

    if reservoir.empty:
        raise ValueError(f"Il dataset è vuoto: {path}")
    reservoir = reservoir.sort_values(ROW_ID, kind="stable").reset_index(drop=True)
    return reservoir, rows_scanned


def _binary_labels(frame: pd.DataFrame, dataset: str) -> tuple[str, np.ndarray]:
    label_column = "Label" if dataset == "ciciot" else "label"
    if label_column not in frame.columns:
        raise ValueError(
            f"Colonna label {label_column!r} non trovata. "
            f"Colonne disponibili: {frame.columns.tolist()}"
        )
    labels = frame[label_column]
    if labels.isna().any():
        raise ValueError(f"La colonna {label_column!r} contiene etichette mancanti.")

    if dataset == "ciciot":
        normalized = labels.astype(str).str.strip().str.upper()
        if (normalized == "").any():
            raise ValueError("Il dataset CICIoT contiene etichette vuote.")
        return label_column, (normalized != "BENIGN").astype(np.int8).to_numpy()

    numeric = pd.to_numeric(labels, errors="coerce")
    if numeric.isna().any() or not set(numeric.unique()).issubset({0, 1}):
        raise ValueError(
            f"Le etichette di {dataset} devono essere binarie (0=normale, 1=anomalia)."
        )
    return label_column, numeric.astype(np.int8).to_numpy()


def _encode_linux_categories(
    fit: pd.DataFrame, other_sets: list[pd.DataFrame]
) -> tuple[pd.DataFrame, list[pd.DataFrame]]:
    from category_encoders import BinaryEncoder

    fit = fit.copy()
    other_sets = [values.copy() for values in other_sets]
    frames = [fit, *other_sets]
    for frame in frames:
        for column in ("CMD", "POLI", "Status", "State"):
            if column in frame.columns:
                values = frame[column].fillna("__MISSING__").astype(str).str.strip()
                if column == "CMD":
                    values = values.str.replace(" ", "-", regex=False)
                frame[column] = values

    if "CMD" in fit.columns:
        encoder = BinaryEncoder(cols=["CMD"], return_df=True)
        fit = encoder.fit_transform(fit)
        other_sets = [encoder.transform(values) for values in other_sets]

    dummy_columns = [
        column for column in ("POLI", "Status", "State") if column in fit.columns
    ]
    if dummy_columns:
        fit = pd.get_dummies(fit, columns=dummy_columns, drop_first=False)
        other_sets = [
            pd.get_dummies(values, columns=dummy_columns, drop_first=False)
            for values in other_sets
        ]
        aligned = [fit, *other_sets]
        columns = fit.columns
        for index in range(1, len(aligned)):
            aligned[index] = aligned[index].reindex(columns=columns, fill_value=0)
        fit, other_sets = aligned[0], aligned[1:]
    return fit, other_sets


def _select_features(
    dataset: str, x_fit: pd.DataFrame, y_fit: np.ndarray, seed: int
) -> list[str]:
    if dataset == "windows":
        normal = x_fit.loc[y_fit == 0]
        anomaly = x_fit.loc[y_fit == 1]
        variance = (normal.var(axis=0) + anomaly.var(axis=0)) / 2
        scores = (normal.mean(axis=0) - anomaly.mean(axis=0)).abs()
        scores = scores.div(np.sqrt(variance.replace(0, np.nan)))
        scores = scores.replace([np.inf, -np.inf], np.nan).fillna(0)
        return scores.sort_values(ascending=False).head(min(40, len(scores))).index.tolist()

    if dataset == "linux":
        forest = RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        )
        forest.fit(x_fit, y_fit)
        order = np.argsort(forest.feature_importances_)[::-1]
        return x_fit.columns[order[: min(15, x_fit.shape[1])]].tolist()

    normal = x_fit.loc[y_fit == 0]
    if normal.empty:
        raise ValueError("La selezione feature CICIoT richiede traffico BENIGN nel training.")
    variance = normal.var(axis=0)
    selected = variance[variance > 1e-8].index.tolist()
    if not selected:
        raise ValueError("Nessuna feature CICIoT supera la soglia di varianza.")
    correlation = normal[selected].corr().abs()
    ordered = variance[selected].sort_values(ascending=False).index.tolist()
    kept: list[str] = []
    for feature in ordered:
        if not kept or correlation.loc[feature, kept].max() < 0.995:
            kept.append(feature)
    return kept


def _prepare_features(
    dataset: str,
    raw_fit: pd.DataFrame,
    y_fit: np.ndarray,
    raw_other: list[pd.DataFrame],
    label_column: str,
    seed: int,
    return_features: bool = False,
) -> tuple:
    excluded = [label_column, ROW_ID]
    if "type" in raw_fit.columns:
        excluded.append("type")
    if dataset == "linux":
        excluded.extend(column for column in ("PID", "RTPR") if column in raw_fit)
    if dataset == "ciciot":
        excluded.extend(column for column in CICIOT_DROP_COLUMNS if column in raw_fit)

    x_fit = raw_fit.drop(columns=excluded).copy()
    other_features = [
        frame.drop(columns=excluded, errors="ignore").copy() for frame in raw_other
    ]
    if dataset == "linux":
        x_fit, other_features = _encode_linux_categories(x_fit, other_features)

    aligned = [x_fit, *other_features]
    columns = x_fit.columns
    for index in range(1, len(aligned)):
        aligned[index] = aligned[index].reindex(columns=columns, fill_value=0)
    x_fit, other_features = aligned[0], aligned[1:]

    x_fit = x_fit.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    other_features = [
        values.apply(pd.to_numeric, errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        )
        for values in other_features
    ]
    medians = x_fit.median().fillna(0)
    x_fit = x_fit.fillna(medians).fillna(0)
    other_features = [values.fillna(medians).fillna(0) for values in other_features]

    scaler = MinMaxScaler()
    scaler_fit = x_fit.loc[y_fit == 0] if dataset == "ciciot" else x_fit
    if scaler_fit.empty:
        raise ValueError("Impossibile stimare lo scaler senza campioni normali.")
    scaler.fit(scaler_fit)
    x_fit = pd.DataFrame(
        scaler.transform(x_fit), columns=x_fit.columns, index=x_fit.index
    )
    other_features = [
        pd.DataFrame(
            scaler.transform(values), columns=values.columns, index=values.index
        )
        for values in other_features
    ]

    if dataset == "ciciot":
        x_fit = x_fit.drop(
            columns=[column for column in CICIOT_DROP_COLUMNS if column in x_fit],
            errors="ignore",
        )
        other_features = [
            values.drop(
                columns=[column for column in CICIOT_DROP_COLUMNS if column in values],
                errors="ignore",
            )
            for values in other_features
        ]
    selected = _select_features(dataset, x_fit, y_fit, seed)
    result = [x_fit[selected].to_numpy(dtype=np.float32)]
    result.extend(values[selected].to_numpy(dtype=np.float32) for values in other_features)
    if return_features:
        return (*result, selected)
    return tuple(result)


def _best_macro_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    if thresholds.size == 0:
        raise ValueError("Impossibile calibrare la soglia: score senza variazioni.")

    positives = int(np.count_nonzero(y_true == 1))
    negatives = len(y_true) - positives
    true_positive = recall[:-1] * positives
    false_positive = np.divide(
        true_positive,
        precision[:-1],
        out=np.zeros_like(true_positive),
        where=precision[:-1] > 0,
    ) - true_positive
    false_positive = np.clip(false_positive, 0, negatives)
    false_negative = positives - true_positive
    true_negative = negatives - false_positive
    f1_anomaly = np.divide(
        2 * true_positive,
        2 * true_positive + false_positive + false_negative,
        out=np.zeros_like(true_positive),
        where=(2 * true_positive + false_positive + false_negative) > 0,
    )
    f1_normal = np.divide(
        2 * true_negative,
        2 * true_negative + false_positive + false_negative,
        out=np.zeros_like(true_negative),
        where=(2 * true_negative + false_positive + false_negative) > 0,
    )
    return float(thresholds[int(np.argmax((f1_anomaly + f1_normal) / 2))])


def _selection_macro_f1(y_true: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    threshold = _best_macro_f1_threshold(y_true, scores)
    prediction = (scores >= threshold).astype(np.int8)
    return f1_score(y_true, prediction, average="macro", zero_division=0), threshold


def _calibration_threshold(
    y_true: np.ndarray, scores: np.ndarray, dataset: str
) -> float:
    if dataset != "ciciot":
        return _best_macro_f1_threshold(y_true, scores)

    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    precision = precision[:-1]
    recall = recall[:-1]
    eligible = precision >= 0.999
    if not eligible.any():
        raise ValueError(
            "Nessuna soglia raggiunge precision >= 0.999, come richiesto "
            "dalla calibrazione CICIoT del VAE."
        )
    beta_squared = 2.0**2
    f_beta = (
        (1 + beta_squared) * precision * recall
        / (beta_squared * precision + recall + 1e-12)
    )
    f_beta[~eligible] = -1
    return float(thresholds[int(np.argmax(f_beta))])


def _fingerprint(values: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(values, dtype=np.int64).tobytes()).hexdigest()[:16]


def _make_splits(
    frame: pd.DataFrame, labels: np.ndarray, dataset: str, seed: int
) -> dict[str, np.ndarray]:
    positions = np.arange(len(frame))
    dev_idx, test_idx = train_test_split(
        positions,
        test_size=0.20,
        random_state=seed,
        stratify=labels,
    )
    normal_dev_idx = dev_idx[labels[dev_idx] == 0]
    type_column = "type" if "type" in frame.columns else "Label"
    stratify_types = frame.iloc[normal_dev_idx][type_column].to_numpy()
    normal_train_idx, _ = train_test_split(
        normal_dev_idx,
        test_size=0.20,
        random_state=42,
        stratify=stratify_types,
    )

    return {
        "dev": dev_idx,
        "normal_train": normal_train_idx,
        "test": test_idx,
    }


def _make_calibration_splits(
    dev_idx: np.ndarray,
    normal_train_idx: np.ndarray,
    frame: pd.DataFrame,
    labels: np.ndarray,
    dataset: str,
) -> tuple[np.ndarray, np.ndarray]:
    available_idx = dev_idx[~np.isin(dev_idx, normal_train_idx)]
    if dataset == "linux" and "type" in frame.columns:
        excluded = {"scanning", "password", "xss", "mitm"}
        available_idx = available_idx[
            ~frame.iloc[available_idx]["type"]
            .astype(str)
            .str.lower()
            .isin(excluded)
            .to_numpy()
        ]
    calibration_fraction = 0.15 if dataset == "ciciot" else 0.20
    calibration_idx, tune_idx = train_test_split(
        available_idx,
        test_size=1 - calibration_fraction,
        random_state=42,
        stratify=labels[available_idx],
    )
    return tune_idx, calibration_idx


def _calibration_subset(
    frame: pd.DataFrame,
    positions: np.ndarray,
    labels: np.ndarray,
    dataset: str,
    seed: int,
) -> np.ndarray:
    selected = positions.copy()
    if dataset == "linux" and "type" in frame.columns:
        excluded = {"scanning", "password", "xss", "mitm"}
        selected = selected[
            ~frame.iloc[selected]["type"].astype(str).str.lower().isin(excluded).to_numpy()
        ]
    if dataset in ("windows", "linux"):
        anomaly_ratio = 10 if dataset == "windows" else 2
        normal = selected[labels[selected] == 0]
        anomaly = selected[labels[selected] == 1]
        target_anomalies = len(normal) * anomaly_ratio
        if len(anomaly) > target_anomalies:
            rng = np.random.default_rng(seed)
            anomaly = rng.choice(anomaly, size=target_anomalies, replace=False)
        selected = np.concatenate((normal, anomaly))
    if np.unique(labels[selected]).size != 2:
        raise ValueError(
            f"Il set di tuning/calibrazione per {dataset} deve contenere entrambe le classi."
        )
    return selected


def _save_result(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    row = pd.DataFrame([result])
    if path.exists():
        previous = pd.read_csv(path)
        same_run = (
            (previous["dataset"] == result["dataset"])
            & (previous["seed"] == result["seed"])
            & (previous["sample_fingerprint"] == result["sample_fingerprint"])
        )
        previous = previous.loc[~same_run]
        row = pd.concat((previous, row), ignore_index=True)
    row.to_csv(path, index=False)


def run_benchmark(
    args: argparse.Namespace,
    model_name: str,
    model_slug: str,
    score_model,
) -> None:
    datasets = list(DATASETS) if args.dataset == "all" else [args.dataset]
    if args.input is not None and len(datasets) != 1:
        raise ValueError("--input richiede la selezione di un solo --dataset.")
    if (
        args.max_train_samples < 1
        or args.max_tuning_samples < 2
        or args.epochs < 1
        or args.pretrain_epochs < 1
        or args.batch_size < 1
    ):
        raise ValueError("Limite training, epoche e batch size devono essere positivi.")

    output = args.output or (
        Path(__file__).resolve().parent
        / "results"
        / f"{model_slug}_comparable_results.csv"
    )
    for dataset in datasets:
        path = args.input if args.input is not None else DATASETS[dataset]
        started = perf_counter()
        print(f"\n[{model_name}] Dataset: {dataset} | {path}")
        frame, rows_scanned = _read_uniform_sample(
            path, args.sample_size, args.chunksize, args.seed
        )
        label_column, labels = _binary_labels(frame, dataset)
        if np.unique(labels).size != 2:
            raise ValueError(
                f"Il campione di {dataset} deve contenere normali e anomalie."
            )
        if labels.sum() < 5 or (labels == 0).sum() < 5:
            raise ValueError("Servono almeno 5 esempi per ciascuna classe nel campione.")

        splits = _make_splits(frame, labels, dataset, args.seed)
        dev_idx = splits["dev"]
        test_idx = splits["test"]
        normal_train_idx = splits["normal_train"]
        rng = np.random.default_rng(args.seed)
        used_train = min(len(normal_train_idx), args.max_train_samples)
        if used_train < len(normal_train_idx):
            normal_train_idx = normal_train_idx[
                rng.choice(len(normal_train_idx), size=used_train, replace=False)
            ]

        tune_pool_idx, calibration_pool_idx = _make_calibration_splits(
            dev_idx, normal_train_idx, frame, labels, dataset
        )
        tune_idx = _calibration_subset(
            frame, tune_pool_idx, labels, dataset, args.seed
        )
        if len(tune_idx) > args.max_tuning_samples:
            tune_idx, _ = train_test_split(
                tune_idx,
                train_size=args.max_tuning_samples,
                random_state=args.seed,
                stratify=labels[tune_idx],
            )
        calibration_idx = _calibration_subset(
            frame, calibration_pool_idx, labels, dataset, args.seed
        )
        raw_fit = frame.iloc[dev_idx]
        raw_others = [
            frame.iloc[tune_idx],
            frame.iloc[calibration_idx],
            frame.iloc[test_idx],
        ]
        x_fit, x_tune, x_calibration, x_test = _prepare_features(
            dataset, raw_fit, labels[dev_idx], raw_others, label_column, args.seed
        )
        row_id_to_position = {
            int(row_id): position
            for position, row_id in enumerate(frame.iloc[dev_idx][ROW_ID].to_numpy())
        }
        train_row_ids = frame.iloc[normal_train_idx][ROW_ID].to_numpy()
        train_positions = [row_id_to_position[int(row_id)] for row_id in train_row_ids]
        x_train = x_fit[train_positions]
        if len(x_train) < 2:
            raise ValueError("Servono almeno 2 campioni normali per il training.")
        for values in (x_fit, x_tune, x_calibration, x_test):
            if not np.isfinite(values).all():
                raise ValueError("Il preprocessing ha prodotto valori non finiti.")

        y_tune = labels[tune_idx]
        y_calibration = labels[calibration_idx]
        y_test = labels[test_idx]
        tune_scores, calibration_scores, test_scores, best_params = score_model(
            x_train, x_tune, y_tune, x_calibration, x_test, args
        )
        tune_scores = np.asarray(tune_scores, dtype=np.float64).reshape(-1)
        calibration_scores = np.asarray(calibration_scores, dtype=np.float64).reshape(-1)
        test_scores = np.asarray(test_scores, dtype=np.float64).reshape(-1)
        if (
            len(tune_scores) != len(y_tune)
            or len(calibration_scores) != len(y_calibration)
            or len(test_scores) != len(y_test)
            or not np.isfinite(tune_scores).all()
            or not np.isfinite(calibration_scores).all()
            or not np.isfinite(test_scores).all()
        ):
            raise ValueError("Il modello ha restituito score mancanti o non validi.")

        selection_f1, _ = _selection_macro_f1(y_tune, tune_scores)
        threshold = _calibration_threshold(
            y_calibration, calibration_scores, dataset
        )
        predictions = (test_scores >= threshold).astype(np.int8)
        tn, fp, fn, tp = confusion_matrix(y_test, predictions, labels=[0, 1]).ravel()
        sample_ids = frame[ROW_ID].to_numpy()
        result = {
            "protocol": PROTOCOL,
            "model": model_name,
            "dataset": dataset,
            "seed": args.seed,
            "sample_fingerprint": _fingerprint(sample_ids),
            "test_fingerprint": _fingerprint(sample_ids[test_idx]),
            "normal_training_fingerprint": _fingerprint(
                frame.iloc[normal_train_idx][ROW_ID].to_numpy()
            ),
            "tuning_fingerprint": _fingerprint(
                frame.iloc[tune_idx][ROW_ID].to_numpy()
            ),
            "calibration_fingerprint": _fingerprint(
                frame.iloc[calibration_idx][ROW_ID].to_numpy()
            ),
            "rows_scanned": rows_scanned,
            "rows_sampled": len(frame),
            "normal_training_rows": len(x_train),
            "tuning_rows": len(y_tune),
            "max_tuning_samples": args.max_tuning_samples,
            "calibration_rows": len(y_calibration),
            "test_rows": len(y_test),
            "normal_test_rows": int(np.count_nonzero(y_test == 0)),
            "anomaly_test_rows": int(np.count_nonzero(y_test == 1)),
            "features": x_train.shape[1],
            "selected_params": json.dumps(best_params, sort_keys=True),
            "threshold_policy": (
                "f_beta=2,min_precision=0.999"
                if dataset == "ciciot"
                else "macro_f1"
            ),
            "tuning_macro_f1": selection_f1,
            "threshold_macro_f1": threshold,
            "accuracy": accuracy_score(y_test, predictions),
            "precision_anomaly": precision_score(y_test, predictions, zero_division=0),
            "recall_anomaly": recall_score(y_test, predictions, zero_division=0),
            "f1_anomaly": f1_score(y_test, predictions, zero_division=0),
            "macro_f1": f1_score(y_test, predictions, average="macro", zero_division=0),
            "balanced_accuracy": balanced_accuracy_score(y_test, predictions),
            "roc_auc": roc_auc_score(y_test, test_scores),
            "pr_auc": average_precision_score(y_test, test_scores),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
            "elapsed_seconds": round(perf_counter() - started, 2),
        }
        _save_result(Path(output), result)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        print(f"Risultati aggiornati in: {Path(output).resolve()}")
