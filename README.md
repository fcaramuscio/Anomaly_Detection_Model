# Network Anomaly Detection with Variational Autoencoders

An academic network and IoT anomaly-detection project built around a Variational Autoencoder (VAE). It includes dataset-specific pipelines for CICIoT, ToN_IoT Windows 10, and ToN_IoT Linux process data, plus a controlled comparison with four baseline models.

The project is intended for research and reproducible experimentation. It is not a production intrusion-detection system and should not be used as the sole security control in an operational network.

## Project Overview

The VAE is trained using normal traffic only. At inference time, each observation receives an anomaly score derived from three signals:

1. Mean squared reconstruction error across all input features.
2. Maximum squared reconstruction error across individual features.
3. KL divergence between the encoded latent distribution and the standard normal prior.

These three signals are combined using a Mahalanobis distance. Its reference mean and covariance are estimated from normal validation observations that were not used to fit the VAE. A score threshold is then selected on a separate, labeled calibration split. Final metrics are calculated on the held-out test split, which is not used to fit preprocessing, tune the threshold, or select model parameters.

The anomaly score itself does not use labels. Labels are used by the current pipelines for feature selection where applicable, for threshold calibration, and for final evaluation. In particular, threshold calibration is supervised; the overall system should therefore not be described as fully unsupervised from end to end.

## Repository Layout

```text
.
|-- benchmark/
|   |-- benchmark_common.py       # Shared sampling, preprocessing, splits and metrics
|   |-- isolation_forest.py
|   |-- oc_svm.py
|   |-- standard_autoencoder.py
|   |-- dagmm.py
|   |-- run_vae_comparable.py
|   `-- results/                  # Existing benchmark CSV outputs
|-- datasets/
|   |-- README.md                 # Dataset acquisition and local setup
|   |-- CICIoT/README.md          # CICIoT schema and exclusion note
|   `-- raw datasets              # Local only; ignored by Git
|-- src/
|   |-- model/
|   |   |-- vae.py
|   |   `-- anomaly_detection_model.py
|   `-- applications/
|       |-- IoT/                   # CICIoT pipeline
|       |-- linux/                 # ToN_IoT Linux pipeline
|       `-- windows/               # ToN_IoT Windows pipeline
`-- README.md
```

Raw datasets are deliberately not uploaded to GitHub. All files under `datasets/` are ignored by Git, while its README files remain tracked. The data must be obtained separately and placed at the expected paths below; this also means a fresh clone contains the instructions but not the CSV inputs. The current executable pipelines use CICIoT, ToN_IoT Windows 10, and ToN_IoT Linux process data. Other ToN_IoT files may be present locally but are not selected by the current entry points. See [`datasets/README.md`](datasets/README.md) before running experiments.

## Requirements

- Python 3.10 or later is recommended.
- Core packages: NumPy, pandas, scikit-learn, category-encoders, Matplotlib, and PyTorch.
- The optional LLM explainability integrations use `requests`; Anthropic and OpenAI integrations additionally require their respective Python SDKs.
- Training can use CUDA when a compatible PyTorch/CUDA installation is available. The model falls back to CPU otherwise.

The repository does not currently include a pinned dependency lockfile. Create an isolated environment and install the core dependencies:

### Windows PowerShell

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install numpy pandas scikit-learn category-encoders matplotlib torch requests
```

### macOS or Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy pandas scikit-learn category-encoders matplotlib torch requests
```

For GPU acceleration, install the PyTorch build that matches the host's operating system, Python version, and CUDA setup using the official PyTorch installation selector. The default `pip install torch` may install a CPU-only build depending on the environment.

To use the optional Anthropic or OpenAI providers, install the corresponding SDK:

```powershell
python -m pip install anthropic openai
```

## Dataset Setup

Place the files at these exact paths relative to the repository root:

| Pipeline | Required CSV path | Expected labels |
| --- | --- | --- |
| CICIoT | `datasets/CICIoT/CICIoT.csv` | `Label`; `BENIGN` is normal and every other label is treated as anomalous |
| ToN_IoT Windows | `datasets/Train_Test_ToN_IoT/Train_Test_Windows_dataset/Train_Test_Windows_10.csv` | `label`; `0` is normal and `1` is anomalous |
| ToN_IoT Linux | `datasets/Train_Test_ToN_IoT/Train_Test_Linux_dataset/Train_Test_Linux_process.csv` | `label`; `0` is normal and `1` is anomalous |

The Windows and Linux preprocessors also require a `type` column for per-attack diagnostics. The Linux pipeline expects the source columns used by its preprocessing code, including `CMD`, `POLI`, `Status`, `State`, `PID`, and `RTPR`.

Use the dataset versions and schemas expected by the code. Dataset providers may change filenames, labels, or terms of use; check the original source and cite it in academic or public materials. Do not redistribute a dataset unless its license permits it.

### GitHub File Size Note

The local CICIoT CSV is about 10.1 GB (9.41 GiB). GitHub rejects individual files above 100 MB in ordinary Git pushes, and Git LFS also has file-size and storage limits. All dataset files are excluded from Git by design; provide authorized source and preparation instructions rather than committing raw data. Do not assume that a dataset present on a developer's machine will be available to someone cloning the repository. See [`datasets/CICIoT/README.md`](datasets/CICIoT/README.md) for its observed schema.

## Running the Application Pipelines

Run commands from the repository root. The scripts resolve imports and dataset paths from their own file locations, so they do not depend on the terminal's current directory for those paths.

### CICIoT

```powershell
python .\src\applications\IoT\main.py
```

This pipeline samples and prepares CICIoT data, trains the VAE on normal observations, calibrates a threshold with $F_2$ while requiring anomaly precision of at least `0.999`, evaluates on the held-out test data, and prints overall and scoped metrics plus per-attack diagnostics.

### ToN_IoT Windows

```powershell
python .\src\applications\windows\main_windows.py
```

The Windows preprocessing split is made before imputation, scaling, or feature selection. Numeric conversion and median imputation are fitted using development data; the scaler and SMD feature ranking are also fitted without using the final test split. The current entry point selects 40 features and calibrates the threshold using macro-F1 with an anomaly-to-normal calibration cap of 10:1.

### ToN_IoT Linux

```powershell
python .\src\applications\linux\main_linux.py
```

The Linux preprocessing split is made before encoding and scaling. Categorical fields are encoded, missing values are handled using development data, and the current entry point selects 15 features using Random Forest importance. It performs an exploratory validation analysis, then calibrates a final threshold using macro-F1 with a 2:1 anomaly-to-normal calibration cap. The script also reports scoped and per-attack metrics.

### Application Outputs

- Precision-recall plots are written beside the corresponding application script as `pr_curve.png` when that pipeline requests a plot.
- The three application scripts request text explanations for selected false positives and false negatives. Their `explainability_report_*.txt` output paths are relative to the current working directory; when launched from the repository root, the files are created there.
- Metrics and per-attack diagnostic tables are printed to the terminal.

The application mains run training immediately when executed. They do not currently provide command-line options to skip explanation generation or change all training settings.

## LLM-Based Explainability

The application mains currently select Groq as their explanation provider. Set `GROQ_API_KEY` in the environment before running a main script. Do not paste API keys into source files, README files, notebooks, or Git history.

### Windows PowerShell

```powershell
$env:GROQ_API_KEY = "your-key"
python .\src\applications\windows\main_windows.py
```

### macOS or Linux

```bash
export GROQ_API_KEY="your-key"
python src/applications/windows/main_windows.py
```

The model also contains integrations for Anthropic, OpenAI, Ollama, and Gemini. To use a different provider, install its dependencies, configure the corresponding environment variable where required, and change `llm_provider` in the application call. Ollama requires a local Ollama server and does not use an API key.

Explainability sends selected feature values and model outcomes to the configured provider. Review data-handling requirements and provider terms before sending real network telemetry or sensitive data to an external service. For local-only use, use Ollama or disable the `explain_anomalies` call in the relevant main script.

> **Credential hygiene:** a Groq credential was found embedded in the application scripts and has been removed from the current source. If it was a valid key, revoke or rotate it immediately. Removing a key from the latest file does not erase it from prior Git commits; check repository history before publishing.

## Comparable Model Benchmarks

The `benchmark/` runners compare:

- Isolation Forest
- One-Class SVM
- Standard Autoencoder
- DAGMM
- VAE using the shared comparable protocol

Run the full benchmark suite from the repository root:

```powershell
python .\benchmark\isolation_forest.py
python .\benchmark\oc_svm.py
python .\benchmark\standard_autoencoder.py
python .\benchmark\dagmm.py
python .\benchmark\run_vae_comparable.py
```

By default, the baseline runners evaluate all three configured datasets, sample up to 5,000,000 rows using chunked uniform reservoir sampling, cap normal training data at 5,000 observations, use a tuning set capped at 20,000 rows, and use seed `42`. The VAE comparable runner uses the same default sample and training caps and defaults to 150 epochs with patience 20. The full CICIoT scan can be slow because the source CSV is very large.

The comparison protocol uses an external stratified 80/20 split. Parameter tuning, threshold calibration, and final test evaluation use disjoint data. Feature selection uses development data, not the external test set. Windows and Linux thresholds use macro-F1; CICIoT uses $F_2$ with minimum anomaly precision `0.999`. The benchmark VAE runner does not call an LLM.

### Smaller Benchmark Runs

Start with one of the smaller ToN_IoT datasets to validate the environment and command line:

```powershell
python .\benchmark\isolation_forest.py --dataset windows --sample-size 20000 --max-train-samples 2000 --max-tuning-samples 5000
python .\benchmark\run_vae_comparable.py --dataset windows --sample-size 20000 --max-train-samples 2000 --epochs 10
```

Available baseline options include `--dataset`, `--input`, `--output`, `--sample-size`, `--chunksize`, `--max-train-samples`, `--max-tuning-samples`, `--epochs`, `--pretrain-epochs`, `--batch-size`, and `--seed`. The VAE comparable runner supports `--dataset`, `--sample-size`, `--max-train-samples`, `--epochs`, and `--patience`. Use `--help` on a runner for its exact options.

Example for a different baseline seed:

```powershell
python .\benchmark\isolation_forest.py --dataset windows --seed 43
```

Use seed `42` across all runners for the supplied comparable protocol. Changing the seed also changes the external split and therefore changes the test set; do not describe results with different seeds as a direct same-test comparison.

### Benchmark Results

- New comparable outputs are written to `benchmark/results/<model>_comparable_results.csv`.
- The VAE comparable output is `benchmark/results/vae_comparable_results.csv`.
- Existing files ending in `_results.csv` are historical outputs and may use a different protocol. Do not combine them with `_comparable_results.csv` without explaining the protocol difference.
- Result rows include dataset/run metadata and metrics such as macro-F1, balanced accuracy, ROC-AUC, and PR-AUC. Fingerprints help check whether runners used matching samples and test splits.

## Reproducibility and Interpretation

- Seeds are fixed in the current training and benchmark code; record any seed or CLI overrides with reported results.
- Record the dataset release, preprocessing settings, feature-selection method, sample caps, epoch count, and threshold-calibration method for each experiment.
- Report class-specific results and per-attack diagnostics as well as aggregate metrics. Highly imbalanced datasets can make accuracy or a single F-score misleading.
- Direct application pipelines and comparable benchmark runners are different experiment paths. Use the comparable runners when making model-to-model claims.
- The project has no automated test suite or pinned dependency lockfile at present. The commands above execute full training experiments; use the smaller benchmark commands first to check a local setup.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| `FileNotFoundError` for a CSV | Run from the repository root and verify the exact filename and directory in the dataset table. Paths are case-sensitive on Linux/macOS. |
| `ModuleNotFoundError: category_encoders` | Install the package with `python -m pip install category-encoders` in the active environment. |
| `GROQ_API_KEY` missing | Set it in the shell environment before launching an application main, or disable the explanation call for an offline run. |
| PyTorch uses CPU | Install a PyTorch build compatible with the machine's CUDA setup and verify CUDA availability in that environment. |
| Benchmark takes a long time | Use `--dataset windows` or `--dataset linux` and lower `--sample-size` for a quick check. CICIoT requires scanning a multi-gigabyte CSV. |
| Pylance cannot resolve installed libraries | Select the same Python environment where the project dependencies were installed. |
