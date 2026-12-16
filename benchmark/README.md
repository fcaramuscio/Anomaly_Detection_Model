# Comparable Model Benchmarks

This directory contains four baseline runners and a VAE runner that share a reproducible preprocessing and evaluation protocol. For the project overview, installation instructions, dataset requirements, and application pipelines, see the [root README](../README.md).

## Run the Benchmarks

Run commands from the repository root:

```powershell
python .\benchmark\isolation_forest.py
python .\benchmark\oc_svm.py
python .\benchmark\standard_autoencoder.py
python .\benchmark\dagmm.py
python .\benchmark\run_vae_comparable.py
```

Each runner accepts `--help`. Baseline runners support `--dataset`, `--input`, `--output`, `--sample-size`, `--chunksize`, `--max-train-samples`, `--max-tuning-samples`, `--epochs`, `--pretrain-epochs`, `--batch-size`, and `--seed`. The VAE comparable runner supports `--dataset`, `--sample-size`, `--max-train-samples`, `--epochs`, and `--patience`.

For a smaller Windows-only run:

```powershell
python .\benchmark\isolation_forest.py --dataset windows --sample-size 20000 --max-train-samples 2000 --max-tuning-samples 5000
python .\benchmark\run_vae_comparable.py --dataset windows --sample-size 20000 --max-train-samples 2000 --epochs 10
```

## Evaluation Protocol

- Protocol: VAE-aligned v4, with a stratified external 80/20 split and seed `42` by default.
- Sampling: datasets are read in chunks of 50,000 rows and uniformly reservoir-sampled up to 5,000,000 rows by default. Smaller datasets are used in full.
- Training: models use normal observations only, capped at 5,000 by default.
- Tuning: baseline parameters are selected on a separate development subset, capped at 20,000 rows by default.
- Calibration and final test: the threshold-calibration set and external test set are kept separate. External test metrics are not used to tune parameters or thresholds.
- Feature selection: Windows uses SMD; Linux uses Random Forest importance; CICIoT removes constant and near-duplicate features based on normal development traffic. Feature selection does not use external test labels.
- Thresholds: Windows and Linux use macro-F1; CICIoT uses $F_2$ with minimum anomaly precision `0.999`.

The VAE comparable runner uses the same selected data, training cap, calibration protocol, and result schema as the baselines. It does not call an LLM.

## Results

Comparable results are written to `benchmark/results/*_comparable_results.csv`. CSV files ending in `_results.csv` are historical outputs and may have been generated using a different protocol; do not combine them with comparable outputs without documenting the difference.

Comparable CSVs include run and dataset metadata, sample/test fingerprints, macro-F1, balanced accuracy, ROC-AUC, and PR-AUC. Fingerprints help verify that different runners used matching samples and external test rows.

To repeat a baseline with another seed:

```powershell
python .\benchmark\isolation_forest.py --dataset windows --seed 43
```

Changing the seed changes the external split and therefore the test set. Use the same seed across runners for a direct same-test comparison, and record all non-default settings when reporting results.
