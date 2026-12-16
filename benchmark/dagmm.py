"""DAGMM benchmark on the Windows, Linux, and CICIoT datasets."""

import argparse
import copy
import math

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from benchmark_common import (
    _selection_macro_f1,
    add_common_arguments,
    run_benchmark,
)


class DAGMM(nn.Module):
    def __init__(self, input_dim, components):
        super().__init__()
        hidden_1 = max(32, min(128, input_dim * 2))
        hidden_2 = max(16, min(64, input_dim))
        latent = max(4, min(16, input_dim // 2))
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_1),
            nn.Tanh(),
            nn.Linear(hidden_1, hidden_2),
            nn.Tanh(),
            nn.Linear(hidden_2, latent),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent, hidden_2),
            nn.Tanh(),
            nn.Linear(hidden_2, hidden_1),
            nn.Tanh(),
            nn.Linear(hidden_1, input_dim),
            nn.Sigmoid(),
        )
        self.estimator = nn.Sequential(
            nn.Linear(latent + 2, 32),
            nn.Tanh(),
            nn.Dropout(0.5),
            nn.Linear(32, components),
            nn.Softmax(dim=1),
        )

    def forward(self, values):
        latent = self.encoder(values)
        reconstructed = self.decoder(latent)
        relative_euclidean = torch.linalg.vector_norm(
            values - reconstructed, dim=1, keepdim=True
        ) / (torch.linalg.vector_norm(values, dim=1, keepdim=True) + 1e-10)
        cosine = torch.sum(values * reconstructed, dim=1, keepdim=True) / (
            torch.linalg.vector_norm(values, dim=1, keepdim=True)
            * torch.linalg.vector_norm(reconstructed, dim=1, keepdim=True)
            + 1e-10
        )
        estimation_features = torch.cat(
            (latent, relative_euclidean, cosine), dim=1
        )
        return reconstructed, estimation_features, self.estimator(estimation_features)


def _estimate_mixture(features, assignments):
    eps = 1e-6
    weights = assignments.sum(dim=0) + eps
    phi = weights / weights.sum()
    means = assignments.transpose(0, 1) @ features / weights.unsqueeze(1)
    centered = features.unsqueeze(1) - means.unsqueeze(0)
    covariances = torch.einsum(
        "nk,nkd,nke->kde", assignments, centered, centered
    ) / weights[:, None, None]
    identity = torch.eye(features.shape[1], device=features.device).unsqueeze(0)
    covariances = covariances + eps * identity
    return phi, means, covariances


def _energy(features, mixture):
    phi, means, covariances = mixture
    dimensions = features.shape[1]
    centered = features[:, None, :] - means[None, :, :]
    inverse = torch.linalg.inv(covariances)
    quadratic = torch.einsum("nkd,kde,nke->nk", centered, inverse, centered)
    sign, log_determinant = torch.linalg.slogdet(covariances)
    if torch.any(sign <= 0):
        raise RuntimeError("DAGMM ha stimato una covarianza non definita positiva.")
    log_probability = -0.5 * (
        dimensions * math.log(2 * math.pi) + log_determinant[None, :] + quadratic
    )
    return -torch.logsumexp(torch.log(phi)[None, :] + log_probability, dim=1)


def _collect_features(model, values, device, batch_size):
    features, assignments = [], []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(values), batch_size):
            batch = torch.as_tensor(
                values[start : start + batch_size], dtype=torch.float32, device=device
            )
            _, estimated_features, gamma = model(batch)
            features.append(estimated_features)
            assignments.append(gamma)
    return torch.cat(features), torch.cat(assignments)


def _score_with_mixture(model, values, mixture, device, batch_size):
    scores = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(values), batch_size):
            batch = torch.as_tensor(
                values[start : start + batch_size], dtype=torch.float32, device=device
            )
            _, features, _ = model(batch)
            scores.append(_energy(features, mixture).cpu().numpy())
    return np.concatenate(scores)


def _fit_candidate(x_train, x_tune, y_tune, args, components):
    if len(x_train) < 4:
        raise ValueError("DAGMM richiede almeno 4 campioni normali per il training.")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    components = min(components, max(1, len(x_train) // 2))
    model = DAGMM(x_train.shape[1], components).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_function = nn.MSELoss()
    tensor_data = TensorDataset(torch.as_tensor(x_train, dtype=torch.float32))
    loader = DataLoader(
        tensor_data,
        batch_size=min(args.batch_size, len(tensor_data)),
        shuffle=True,
    )

    for epoch in range(args.pretrain_epochs):
        model.train()
        total_loss = 0.0
        for (batch,) in loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            reconstructed = model.decoder(model.encoder(batch))
            loss = loss_function(reconstructed, batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch)
        print(
            f"  pretraining DAGMM {epoch + 1}/{args.pretrain_epochs} "
            f"- MSE: {total_loss / len(x_train):.6f}"
        )

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        for (batch,) in loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            reconstructed, features, assignments = model(batch)
            mixture = _estimate_mixture(features, assignments)
            energy = _energy(features, mixture).mean()
            covariance_penalty = torch.sum(
                1.0 / (torch.diagonal(mixture[2], dim1=1, dim2=2) + 1e-6)
            )
            reconstruction_loss = loss_function(reconstructed, batch)
            loss = reconstruction_loss + 0.1 * energy + 0.005 * covariance_penalty
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch)
        print(
            f"  epoca DAGMM {epoch + 1}/{args.epochs} "
            f"- loss: {total_loss / len(x_train):.6f}"
        )

    train_features, train_assignments = _collect_features(model, x_train, device, args.batch_size)
    mixture = _estimate_mixture(train_features, train_assignments)
    tune_scores = _score_with_mixture(model, x_tune, mixture, device, args.batch_size)
    tuning_f1, _ = _selection_macro_f1(y_tune, tune_scores)
    print(f"  componenti DAGMM={components}: tuning macro-F1={tuning_f1:.4f}")
    return model, device, mixture, tune_scores, tuning_f1


def score_model(x_train, x_tune, y_tune, x_calibration, x_test, args):
    best_model = None
    best_device = None
    best_mixture = None
    best_tune_scores = None
    best_components = None
    best_tune_f1 = -1.0
    for components in (2, 4):
        model, device, mixture, tune_scores, tuning_f1 = _fit_candidate(
            x_train, x_tune, y_tune, args, components
        )
        if tuning_f1 > best_tune_f1:
            best_model = copy.deepcopy(model)
            best_device = device
            best_mixture = tuple(value.detach().clone() for value in mixture)
            best_tune_scores = tune_scores
            best_components = min(components, max(1, len(x_train) // 2))
            best_tune_f1 = tuning_f1

    calibration_scores = _score_with_mixture(
        best_model, x_calibration, best_mixture, best_device, args.batch_size
    )
    test_scores = _score_with_mixture(
        best_model, x_test, best_mixture, best_device, args.batch_size
    )
    return (
        best_tune_scores,
        calibration_scores,
        test_scores,
        {"components": best_components, "epochs": args.epochs,
         "pretrain_epochs": args.pretrain_epochs},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    args = parser.parse_args()
    run_benchmark(args, "DAGMM", "dagmm", score_model)


if __name__ == "__main__":
    main()
