"""One-Class SVM benchmark on the Windows, Linux, and CICIoT datasets."""

import argparse

import numpy as np
from sklearn.svm import OneClassSVM

from benchmark_common import (
    _selection_macro_f1,
    add_common_arguments,
    run_benchmark,
)


def _score_in_batches(model, values, batch_size):
    scores = []
    for start in range(0, len(values), batch_size):
        stop = start + batch_size
        scores.append(-model.decision_function(values[start:stop]).reshape(-1))
    return np.concatenate(scores)


def _fit_and_score(x_train, values, nu, gamma, args):
    model = OneClassSVM(kernel="rbf", gamma=gamma, nu=nu)
    model.fit(x_train)
    return _score_in_batches(model, values, args.batch_size)


def score_model(x_train, x_tune, y_tune, x_calibration, x_test, args):
    candidates = [
        {"nu": nu, "gamma": gamma}
        for nu in (0.01, 0.05, 0.1)
        for gamma in ("scale", "auto")
    ]
    best_params = None
    best_tune_scores = None
    best_tune_f1 = -1.0
    for candidate in candidates:
        tune_scores = _fit_and_score(
            x_train, x_tune, candidate["nu"], candidate["gamma"], args
        )
        tune_f1, _ = _selection_macro_f1(y_tune, tune_scores)
        print(
            f"  nu={candidate['nu']}, gamma={candidate['gamma']}: "
            f"tuning macro-F1={tune_f1:.4f}"
        )
        if tune_f1 > best_tune_f1:
            best_params = candidate
            best_tune_scores = tune_scores
            best_tune_f1 = tune_f1

    calibration_scores = _fit_and_score(
        x_train, x_calibration, best_params["nu"], best_params["gamma"], args
    )
    test_scores = _fit_and_score(
        x_train, x_test, best_params["nu"], best_params["gamma"], args
    )
    return best_tune_scores, calibration_scores, test_scores, best_params


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    args = parser.parse_args()
    run_benchmark(args, "One-Class SVM", "oc_svm", score_model)


if __name__ == "__main__":
    main()
