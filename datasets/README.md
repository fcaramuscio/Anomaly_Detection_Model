# Dataset Setup

This folder contains local input data for the anomaly-detection pipelines. **No dataset files are tracked or uploaded to GitHub.** The root `.gitignore` excludes every file under `datasets/` while allowing this document and nested `README.md` files to be tracked. The ignore rules do not delete or move local files.

## Required Local Files

After obtaining the datasets from their authorized sources, place the CSVs at these paths relative to the repository root:

| Pipeline | Required local path | Label format |
| --- | --- | --- |
| CICIoT | `datasets/CICIoT/CICIoT.csv` | `Label`; `BENIGN` is normal, all other non-empty labels are anomalies |
| ToN_IoT Windows | `datasets/Train_Test_ToN_IoT/Train_Test_Windows_dataset/Train_Test_Windows_10.csv` | `label`; `0` is normal, `1` is anomalous |
| ToN_IoT Linux | `datasets/Train_Test_ToN_IoT/Train_Test_Linux_dataset/Train_Test_Linux_process.csv` | `label`; `0` is normal, `1` is anomalous |

Windows and Linux inputs also need a `type` column for per-attack diagnostics. The Linux preprocessing expects the columns documented in the root README and implemented in `src/applications/linux/preprocessing_linux.py`.

The workspace may contain additional ToN_IoT IoT-device, Linux, network, or Windows CSVs. The current application mains and comparable benchmark configuration use only the three files listed above. Other CSVs are ignored too and are not needed for those runs.

## CICIoT File Note

The local CICIoT file is approximately 10.1 GB, which is too large for a regular GitHub file upload. Its observed schema is 39 flow features plus the `Label` column. See [`CICIoT/README.md`](CICIoT/README.md) for details. Keep the file locally and obtain it independently when setting up a new machine.

## Data Rights and Reproducibility

Dataset files are not included because of their size and because redistribution rights are separate from the project's source code. Verify the terms of each dataset before sharing it, and record the source, release/version, and any local concatenation or preprocessing steps used in an experiment. A public code repository does not grant permission to redistribute its input datasets.

If a required CSV is missing, the corresponding main script will stop with `FileNotFoundError`. Consult the file paths above, then see the root [`README.md`](../README.md) for installation and run commands.