# CICIoT Dataset

This directory is the local data location for the CICIoT input used by this project. The expected filename is `CICIoT.csv`:

```text
datasets/CICIoT/CICIoT.csv
```

## Why the CSV Is Excluded from GitHub

The dataset has **10,105,457,570 bytes** (about **10.1 GB**, or **9.41 GiB**). GitHub rejects individual files larger than 100 MB in ordinary Git pushes, so this raw CSV is excluded by the repository-root [`.gitignore`](../../.gitignore).

The file has **not** been deleted from this computer. The ignore rule only prevents Git from adding it to the repository; the application and benchmark can still read it at the path above. Git LFS is not a suitable default for a file of this size because file-size limits and storage quotas depend on the plan. Obtain the data from an authorized source or approved external storage, then place the CSV here. Do not redistribute it unless its license allows redistribution.

## File Composition

The CSV header contains **40 columns**: **39 flow features** and one target column named `Label`. Each data row represents a traffic-flow observation. The features describe flow and packet statistics, TCP flag indicators and counts, protocol/service indicators, and aggregate values such as minimum, maximum, average, standard deviation, total size, inter-arrival time, packet count, and variance.

The project expects the `Label` column to contain the traffic class. In the current CICIoT preprocessing and benchmark code, `BENIGN` is mapped to normal (`0`); every other non-empty label is mapped to anomalous (`1`). The original label names are useful for class-specific diagnostics, but the current model evaluation is binary.

The comparable benchmark excludes these configured columns before feature selection: `Telnet`, `SMTP`, `IRC`, `IGMP`, `cwr_flag_number`, `ece_flag_number`, `IPv`, `LLC`, `DHCP`, `SSH`, and `Number`. It also performs its development-set feature preparation as defined in [`benchmark_common.py`](../../benchmark/benchmark_common.py).

This note documents the schema observed in the local file. It does not claim total row counts, per-class counts, or class percentages; calculating those values requires scanning the complete multi-gigabyte CSV. Record the exact upstream release, source, and any merge or preprocessing steps when publishing experiment results.