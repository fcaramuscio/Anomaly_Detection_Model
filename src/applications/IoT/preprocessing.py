"""CICIoT preprocessing with a held-out test set and bounded row sampling."""

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmark.benchmark_common import (
    ROW_ID,
    _binary_labels,
    _fingerprint,
    _make_splits,
    _prepare_features,
    _read_uniform_sample,
)


def Preprocessing(
    path,
    sample_size=5_000_000,
    chunksize=50_000,
    random_state=42,
    return_metadata=False,
):
    frame, rows_scanned = _read_uniform_sample(
        Path(path), sample_size, chunksize, random_state
    )
    label_column, labels = _binary_labels(frame, "ciciot")
    splits = _make_splits(frame, labels, "ciciot", random_state)
    dev_idx = splits["dev"]
    test_idx = splits["test"]

    x_dev, x_test, feature_names = _prepare_features(
        "ciciot",
        frame.iloc[dev_idx],
        labels[dev_idx],
        [frame.iloc[test_idx]],
        label_column,
        random_state,
        return_features=True,
    )
    dev_index = frame.iloc[dev_idx][ROW_ID].to_numpy()
    test_index = frame.iloc[test_idx][ROW_ID].to_numpy()
    X_dev = pd.DataFrame(x_dev, columns=feature_names, index=dev_index)
    X_test = pd.DataFrame(x_test, columns=feature_names, index=test_index)
    y_dev = pd.Series(labels[dev_idx], index=dev_index, name="label")
    y_test = pd.Series(labels[test_idx], index=test_index, name="label")
    type_dev = pd.Series(
        frame.iloc[dev_idx][label_column].to_numpy(),
        index=dev_index,
        name="type",
    )
    type_test = pd.Series(
        frame.iloc[test_idx][label_column].to_numpy(),
        index=test_index,
        name="type",
    )
    X_normal_dev = X_dev.loc[y_dev == 0]

    print(
        f"Righe lette: {rows_scanned} | campione: {len(frame)} | "
        f"sviluppo: {len(X_dev)} | test esterno: {len(X_test)}"
    )
    print(
        f"Feature mantenute: {len(feature_names)} | "
        f"normali nello sviluppo: {len(X_normal_dev)}"
    )
    output = (
        X_dev,
        X_normal_dev,
        y_dev,
        len(feature_names),
        type_dev,
        X_test,
        y_test,
        type_test,
    )
    if return_metadata:
        metadata = {
            "rows_scanned": rows_scanned,
            "rows_sampled": len(frame),
            "sample_fingerprint": _fingerprint(frame[ROW_ID].to_numpy()),
            "test_fingerprint": _fingerprint(test_index),
        }
        return (*output, metadata)
    return output
