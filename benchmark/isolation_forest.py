"""Isolation Forest benchmark on the Windows, Linux, and CICIoT datasets."""

import argparse

from sklearn.ensemble import IsolationForest

from benchmark_common import (
    _selection_macro_f1,
    add_common_arguments,
    run_benchmark,
)


def _fit_and_score(x_train, values, args, max_samples):
    model = IsolationForest(
        n_estimators=300,
        max_samples=max_samples,
        contamination="auto",
        random_state=args.seed,
        n_jobs=-1,
    )
    model.fit(x_train)
    return -model.score_samples(values)


def score_model(x_train, x_tune, y_tune, x_calibration, x_test, args):
    candidates = list(
        dict.fromkeys((min(256, len(x_train)), min(1024, len(x_train)), "auto"))
    )
    best_params = None
    best_tune_scores = None
    best_tune_f1 = -1.0
    for max_samples in candidates:
        tune_scores = _fit_and_score(x_train, x_tune, args, max_samples)
        tune_f1, _ = _selection_macro_f1(y_tune, tune_scores)
        print(
            f"  max_samples={max_samples}: "
            f"tuning macro-F1={tune_f1:.4f}"
        )
        if tune_f1 > best_tune_f1:
            best_params = {"max_samples": max_samples}
            best_tune_scores = tune_scores
            best_tune_f1 = tune_f1

    max_samples = best_params["max_samples"]
    calibration_scores = _fit_and_score(x_train, x_calibration, args, max_samples)
    test_scores = _fit_and_score(x_train, x_test, args, max_samples)
    return best_tune_scores, calibration_scores, test_scores, best_params


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    args = parser.parse_args()
    run_benchmark(args, "Isolation Forest", "isolation_forest", score_model)


if __name__ == "__main__":
    main()
