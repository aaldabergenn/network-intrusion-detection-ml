# ML-4812 — Machine Learning and MLOps Practical Assignment 2024/2025

## Overview

This repository contains the source code and reproducible notebooks for a machine learning pipeline for the NorthArc
Financial Services intrusion-detection scenario. The pipeline uses the **KDD Cup
1999 dataset (10 % corrected subset)** as a stand-in for the bank's network logs.

---

## Repository Structure

```
.
├── config.yaml                        # All configurable values (paths, seeds, hyperparams)
├── README.md                          # This file
├── predict.py                         # Task 1.5 — single-record inference script
│
├── 01_data_preparation.ipynb          # Preliminary — data loading, cleaning, splitting
├── 02_supervised_regression.ipynb     # Task 1 — regression pipeline
├── 03_unsupervised_clustering.ipynb   # Task 2 — clustering & anomaly detection
│
├── utils/
│   ├── __init__.py
│   ├── config.py                      # Cached YAML loader
│   └── logger.py                      # Centralised logging
│
├── data/                              # Small figures and feature names
│   └── kddcup.names                  # Original dataset must be downloaded separately
│
├── models/                            # Created automatically when notebooks are run (not tracked)
│
└── logs/                              # Log files (created at runtime)
    └── ml4812.log
```

---

## Dataset

**KDD Cup 1999 — 10 % corrected subset** (~494 000 records, 41 features + label).

The raw dataset is **not included** in this public repository because of its size. Download it from the source:

```
https://kdd.ics.uci.edu/databases/kddcup99/kddcup99.html
```

Download `kddcup.data_10_percent.gz`, decompress, and place the result at
`data/kddcup.data_10_percent_corrected`.

---

## Environment Setup

### 1. Create and activate a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate          # Linux / macOS
# venv\Scripts\activate           # Windows
```

### 2. Install dependencies

```bash
pip install numpy pandas scikit-learn matplotlib seaborn joblib pyyaml jupyter
```

Pinned versions known to work:

| Package      | Version |
|-------------|---------|
| numpy        | ≥ 1.24  |
| pandas       | ≥ 2.0   |
| scikit-learn | ≥ 1.3   |
| matplotlib   | ≥ 3.7   |
| seaborn      | ≥ 0.12  |
| joblib       | ≥ 1.3   |
| pyyaml       | ≥ 6.0   |
| jupyter      | ≥ 1.0   |

---

## Reproducing All Deliverables

Run the notebooks **in order** from the repository root. Each notebook must be
executed with cleared output before submission.

### Step 1 — Data Preparation

```bash
jupyter nbconvert --to notebook --execute 01_data_preparation.ipynb \
        --output 01_data_preparation.ipynb
```

This step:
- Loads the raw KDD data
- Encodes categoricals, scales features, derives the severity target
- Saves processed `.npy` arrays and the fitted scaler to `data/` and `models/`

### Step 2 — Supervised Regression (Task 1)

```bash
jupyter nbconvert --to notebook --execute 02_supervised_regression.ipynb \
        --output 02_supervised_regression.ipynb
```

Produces:
- Linear Regression and Random Forest baselines
- GridSearchCV-tuned Random Forest
- Feature importance chart (`data/feature_importance.png`)
- Saved model (`models/rf_regressor.joblib`)

### Step 3 — Unsupervised Clustering (Task 2)

```bash
jupyter nbconvert --to notebook --execute 03_unsupervised_clustering.ipynb \
        --output 03_unsupervised_clustering.ipynb
```

Produces:
- PCA projection scatter plot (`data/pca_projection.png`)
- Elbow + Silhouette diagnostics (`data/kmeans_diagnostics.png`)
- K-Means and DBSCAN cluster plots (`data/cluster_comparison.png`)
- Isolation Forest anomaly analysis
- Saved models in `models/`

### Step 4 — Run the inference script

```bash
# Demo record (normal HTTP traffic)
python predict.py

# Custom record as JSON
python predict.py '{"duration": 0, "protocol_type": "tcp", "service": "ftp_data",
  "flag": "SF", "src_bytes": 491, "dst_bytes": 0, "land": 0,
  "wrong_fragment": 0, "urgent": 0, "hot": 0, "num_failed_logins": 0,
  "logged_in": 0, "num_compromised": 0, "root_shell": 0, "su_attempted": 0,
  "num_root": 0, "num_file_creations": 0, "num_shells": 0,
  "num_access_files": 0, "num_outbound_cmds": 0, "is_host_login": 0,
  "is_guest_login": 0, "count": 2, "srv_count": 2, "serror_rate": 0,
  "srv_serror_rate": 0, "rerror_rate": 0, "srv_rerror_rate": 0,
  "same_srv_rate": 1.0, "diff_srv_rate": 0, "srv_diff_host_rate": 0,
  "dst_host_count": 150, "dst_host_srv_count": 25,
  "dst_host_same_srv_rate": 0.17, "dst_host_diff_srv_rate": 0.03,
  "dst_host_same_src_port_rate": 0.17, "dst_host_srv_diff_host_rate": 0,
  "dst_host_serror_rate": 0, "dst_host_srv_serror_rate": 0,
  "dst_host_rerror_rate": 0.05, "dst_host_srv_rerror_rate": 0}'
```

---

## Reproducibility

The notebooks set `random_state=42` where applicable. Exact numerical reproducibility can also depend on package versions and the execution environment.

---

## Portfolio Note

This is an academic machine-learning project, not a production intrusion-detection service. Attack-severity targets are derived from predefined label mappings rather than independently verified real-world severity scores. Large datasets, processed arrays, and trained models are intentionally excluded. To reproduce the workflow, download the dataset and run the notebooks in sequence. The inference script requires generated model artifacts.

## Academic Integrity

All code and written analysis in this submission is the original work of the
student. External references consulted during development are cited inline in
the relevant notebook markdown cells. No AI-generated content has been submitted
as the student's own work without attribution.
