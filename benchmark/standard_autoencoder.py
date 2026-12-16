"""Standard Autoencoder benchmark on the Windows, Linux, and CICIoT datasets."""

import argparse
import copy

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from benchmark_common import (
    _selection_macro_f1,
    add_common_arguments,
    run_benchmark,
)


class Autoencoder(nn.Module):
    def __init__(self, input_dim, latent_fraction):
        super().__init__()
        hidden_1 = max(32, min(128, input_dim * 2))
        hidden_2 = max(16, min(64, input_dim))
        latent = max(2, min(16, round(input_dim * latent_fraction)))
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_1),
            nn.ReLU(),
            nn.Linear(hidden_1, hidden_2),
            nn.ReLU(),
            nn.Linear(hidden_2, latent),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent, hidden_2),
            nn.ReLU(),
            nn.Linear(hidden_2, hidden_1),
            nn.ReLU(),
            nn.Linear(hidden_1, input_dim),
            nn.Sigmoid(),
        )

    def forward(self, values):
        return self.decoder(self.encoder(values))


def _reconstruction_scores(model, values, device, batch_size):
    scores = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(values), batch_size):
            batch = torch.as_tensor(
                values[start : start + batch_size], dtype=torch.float32, device=device
            )
            scores.append(torch.mean((model(batch) - batch) ** 2, dim=1).cpu().numpy())
    return np.concatenate(scores)


def _fit_candidate(x_train, x_tune, y_tune, args, latent_fraction, learning_rate):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Autoencoder(x_train.shape[1], latent_fraction).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_function = nn.MSELoss()
    tensor_data = TensorDataset(torch.as_tensor(x_train, dtype=torch.float32))
    loader = DataLoader(
        tensor_data,
        batch_size=min(args.batch_size, len(tensor_data)),
        shuffle=True,
    )

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        for (batch,) in loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            loss = loss_function(model(batch), batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch)
        print(
            f"  AE latent_fraction={latent_fraction}, epoca "
            f"{epoch + 1}/{args.epochs} - MSE normale: "
            f"{total_loss / len(x_train):.6f}"
        )

    tune_scores = _reconstruction_scores(model, x_tune, device, args.batch_size)
    tuning_f1, _ = _selection_macro_f1(y_tune, tune_scores)
    print(f"  tuning macro-F1={tuning_f1:.4f}")
    return model, device, tune_scores, tuning_f1


def score_model(x_train, x_tune, y_tune, x_calibration, x_test, args):
    best_model = None
    best_device = None
    best_tune_scores = None
    best_params = None
    best_tune_f1 = -1.0

    for latent_fraction in (0.25, 0.5):
        learning_rate = 1e-3
        model, device, tune_scores, tuning_f1 = _fit_candidate(
            x_train,
            x_tune,
            y_tune,
            args,
            latent_fraction,
            learning_rate,
        )
        if tuning_f1 > best_tune_f1:
            best_model = copy.deepcopy(model)
            best_device = device
            best_tune_scores = tune_scores
            best_params = {
                "latent_fraction": latent_fraction,
                "learning_rate": learning_rate,
                "epochs": args.epochs,
            }
            best_tune_f1 = tuning_f1

    calibration_scores = _reconstruction_scores(
        best_model, x_calibration, best_device, args.batch_size
    )
    test_scores = _reconstruction_scores(
        best_model, x_test, best_device, args.batch_size
    )
    return best_tune_scores, calibration_scores, test_scores, best_params


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    args = parser.parse_args()
    run_benchmark(args, "Standard Autoencoder", "standard_autoencoder", score_model)


if __name__ == "__main__":
    main()
