# Fishing Boat Catch Prediction — Kochi (`MP211`)

**Course:** SCSE3040 — MLOps Mini Project  
**Group ID:** `G147`  
**Problem ID:** `MP211` (Fishing Boat Catch — Kochi)  
**Faculty:** Ravi Pratap | **Batch:** 42  

## Interactive forecast

Open the [GitHub Pages dashboard](https://anshmaan29.github.io/G147-Fishing-Boat-Catch-Prediction/) to enter trip details, estimate the catch, and download a receipt. For a local preview, run `uvicorn app.main:app` and open `http://127.0.0.1:8000/`.

The dashboard evaluates the trained Ridge model in the browser using the parameters in `docs/model.json`. After replacing `models/model.joblib` with a new Ridge model, run `python scripts/export_browser_model.py` to update the browser export. The Python API remains available through `/predict`.

## Group Members

| Enrolment Number | Member Name |
|---|---|
| `S24CSEU0464` | SanskarGupta |
| `S24CSEU0458` | SanchitKukreja |
| `S24CSEU0637` | ANSHMAANSINGH |
| `S24CSEU0477` | Satvikyadav |

---

## 1. Business Problem & Prediction Target

**Client:** Kochi Fisherfolk Cooperative (simulated cooperative supplying Kochi morning fish auctions).

Before fishing boats return to shore, the cooperative must book the right quantity of ice and transport trucks so fresh catch is not wasted. The objective is to build an end-to-end, reproducible MLOps **regression** pipeline that predicts:

- **Target variable:** `catch_kg` — total fish brought back per trip, in kilograms (`kg`).
- **Primary evaluation metric:** **MAE** (Mean Absolute Error, in `kg`).

### Model Input Features (8 Pre-Trip / Operational Fields)

| Feature | Type | Unit / Canonical Values |
|---|---|---|
| `trip_hours` | numeric (`float`) | hours (API constraint: `>= 1.5`) |
| `distance_from_shore_km` | numeric (`float`) | kilometres |
| `crew` | numeric (`int`) | crew count on board |
| `wave_height_m` | numeric (`float`) | metres (API constraint: `<= 5`) |
| `water_temp_c` | numeric (`float`) | degrees Celsius |
| `net_length_m` | numeric (`int`/`float`) | metres |
| `boat` | categorical (`str`) | `country_boat`, `motorised`, `trawler` |
| `harbour` | categorical (`str`) | `North Jetty`, `South Jetty`, `Lagoon` |

`kg_sold_at_auction` is a post-outcome leaking column known only *after* auction sales and is excluded from all training, validation, and inference stages.

---

## 2. Dataset Descriptions & Original Fingerprints

All original raw datasets are preserved byte-for-byte under `data/raw/`.

| File | Tracking | Period | Rows × Cols | Role | Original SHA-256 |
|---|---|---|---:|---|---|
| `data/raw/train.csv` | DVC (`train.csv.dvc`) | Jan–Jun 2026 | `1000 × 12` | Raw training dataset (contains data-quality defects) | `0faf352daec89cba65bd40f53b507344e2c4446a1940cb33469bca7c303ee1c4` |
| `data/raw/later.csv` | DVC (`later.csv.dvc`) | Jul–Aug 2026 | `300 × 12` | Post-deployment monsoon data (clean; used for drift, per-harbour MAE, and 70/30 v2 retraining) | `28736cc4a8d193545f91fb32a6ccd9d1792d351bcb00317205f4ae4bc3283fe9` |
| `data/raw/holdout_features.csv` | Git | Sep 2026 | `250 × 10` | Unlabeled holdout features for final `@champion` inference | `0e3507091e050c007aafe720160285f677d81faeec7dd36896df3f72d93fe306` |

---

## 3. Project Architecture & Data Flow

```text
data/raw/train.csv (DVC) ──► src/mp211/data.py ──► data/processed/train_clean.csv
data/raw/later.csv (DVC)        (7-issue audit       & reports/data_audit.json
data/raw/holdout_features.csv    + leak-free clean)               │
                                                                  ▼
                                                        src/mp211/train.py
                                                   (4 sklearn Pipelines + 5-fold CV)
                                                                  │
                                            ┌─────────────────────┴─────────────────────┐
                                            ▼                                           ▼
                                       mlflow.db                               models/model.joblib
                            (experiment mp211_fishing_catch;                 (exported @champion)
                             registry mp211_catch_regressor)                            │
                                            │                                           ▼
data/raw/later.csv ──► src/mp211/monitoring.py                                    app/main.py
                       (10-bin PSI, per-harbour MAE,                     (FastAPI /health & /predict,
                        chronological 70/30 v2 retrain,                   Pydantic Field rules,
                        5% promotion gate -> v2 @champion)                stdout JSON logging)
                                            │                                           │
                                            ▼                                           ▼
                                   src/mp211/predict.py                       Dockerfile -> mp211-api:1.0
                             (loads @champion v2 on holdout)                  k8s/deployment.yaml & service.yaml
                                            │                                 .github/workflows/ci.yml (pytest)
                                            ▼
                           predictions/holdout_predictions.csv
```

---

## 4. Repository Structure

```text
G147_MP211/
├── README.md
├── PROBLEM.md
├── STUDENT_HANDBOOK.md
├── GROUP.md
├── params.yaml                         # Central config loaded via yaml.safe_load
├── pyproject.toml                      # pytest pythonpath & testpaths configuration
├── requirements.txt                    # Pinned runtime, training, and test dependencies
├── requirements-dev.txt                # Extends requirements.txt with pinned dvc
├── Dockerfile                          # python:3.12-slim container -> mp211-api:1.0
├── .dockerignore
├── .gitignore
├── .dvc/config                         # DVC configuration (local tracking)
├── .github/workflows/ci.yml            # GitHub Actions pytest workflow (starts with on:)
├── mlflow.db                           # SQLite MLflow tracking & model registry DB
├── data/
│   └── raw/
│       ├── train.csv.dvc               # DVC metadata (md5: d729f470..., size: 76432)
│       ├── later.csv.dvc               # DVC metadata (md5: 1483ea5a..., size: 22966)
│       ├── holdout_features.csv        # Committed holdout features (250 rows)
│       └── .gitignore                  # Ignores /train.csv and /later.csv
├── src/
│   └── mp211/
│       ├── __init__.py
│       ├── utils.py                    # yaml.safe_load config loader & SHA-256 utilities
│       ├── data.py                     # 7 data-quality detectors & leak-free cleaning
│       ├── train.py                    # 4-model CV training, MLflow logging & v1 registry
│       ├── monitoring.py               # 10-bin PSI, harbour MAE, 70/30 v2 retrain & gate
│       └── predict.py                  # @champion batch inference & CSV validation
├── app/
│   ├── __init__.py
│   └── main.py                         # FastAPI service (/health, /predict, JSON stdout logs)
├── models/
│   └── model.joblib                    # Serialized final @champion (v2) sklearn Pipeline
├── predictions/
│   └── holdout_predictions.csv         # 250 final predictions (record_id,prediction)
├── reports/
│   ├── findings.yaml                   # Official marking form (all measured values filled)
│   ├── data_audit.json                 # Reproducible 7-issue audit evidence
│   ├── training_metrics.json           # Phase 5 model comparison & MLflow run IDs
│   ├── monitoring_report.json          # Phase 10 PSI, harbour MAE, split & promotion gate
│   ├── holdout_predictions_report.json # Phase 11 prediction validation & registry metadata
│   ├── final_verification.md           # Phase 12 15-point final audit summary
│   └── final_verification.json         # Machine-readable Phase 12 audit output
├── k8s/
│   ├── deployment.yaml                 # Deployment mp211-api (4 replicas, probes)
│   └── service.yaml                    # ClusterIP Service mp211-svc (80 -> 8000)
└── tests/
    ├── __init__.py
    ├── test_data.py                    # Synthetic tests for all 7 data detectors & cleaning
    ├── test_model.py                   # Synthetic pipeline tests & champion artifact test
    ├── test_api.py                     # FastAPI TestClient, 422 rules & JSON stdout logs
    ├── test_monitoring.py              # Synthetic PSI, harbour MAE, 70/30 split & gate tests
    └── test_predict.py                 # Synthetic & artifact holdout prediction tests
```

---

## 5. Environment Setup & Dependency Installation

All dependencies are pinned with exact `==` versions for Python `3.12` parity across local runs, Docker (`python:3.12-slim`), and CI.

```powershell
# Create and activate a Python 3.12 virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install pinned runtime/training/testing libraries
pip install -r requirements.txt

# (Optional for local DVC commands) also install pinned DVC
pip install -r requirements-dev.txt
```

On Linux/macOS:
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## 6. Data Preparation, Seven Findings & Cleaning

Run the reproducible audit and cleaning pipeline (configured via `params.yaml`):

```powershell
$env:PYTHONPATH = "src"
python -m mp211.data --clean --save-audit
```

This generates `data/processed/train_clean.csv` (`1000 × 11`, gitignored) and saves full evidence to `reports/data_audit.json` without modifying any raw CSV bytes.

### Summary of All Seven Data-Quality Findings (`reports/findings.yaml`)

| # | Issue | Present | Measured Findings & Cleaning Action |
|---|---|---:|---|
| 1 | `leaking_column` | `true` | `column: "kg_sold_at_auction"` — absent from `holdout_features.csv`, Spearman corr `0.9719` (bulk Pearson `0.9981`) with `catch_kg`. **Action:** dropped from cleaned dataset and excluded from all features. |
| 2 | `unit_mixup` | `false` | All per-harbour numeric max/min mean ratios lie in `1.0015–1.0619` (`null` details). |
| 3 | `sentinel_value` | `false` | Zero negative/impossible repeated sentinel codes across all numeric columns (`null` details). |
| 4 | `duplicate_rows` | `false` | `0` exact duplicate rows and `0` duplicate `record_id` values (`null` details). |
| 5 | `stuck_sensor` | `false` | Chronologically sorted longest identical run is 3 rows (`crew`, discrete); zero constant multi-day runs (`null` details). |
| 6 | `target_typos` | `true` | `count: 8` — 8 rows (`R00106`, `R00107`, `R00228`, `R00361`, `R00371`, `R00399`, `R00568`, `R00913`) sit above a `779.3 kg` empty gap (`1428.0–4205.0 kg` vs bulk max `648.7 kg`). **Action:** detected purely from `catch_kg` distribution and divided by `10.0` (`target_typo_strategy: "divide"`), preserving all 1,000 rows (`catch_kg` mean `395.54 -> 373.96 kg`, max `4205.0 -> 648.7 kg`). |
| 7 | `spelling_variants` | `true` | `column: "boat"`, `true_levels: 3` — `19` raw distinct strings (`150` non-canonical rows: whitespace, casing, spaces, dot abbreviations `mot.`, `tra.`, `cou.`). **Action:** canonicalized against clean levels from `later.csv` (`motorised`: 443, `trawler`: 302, `country_boat`: 255). |

---

## 7. DVC Configuration & Raw Data Integrity

DVC is initialized locally (`.dvc/config` with no external remote configured):

- `data/raw/train.csv` -> tracked by `data/raw/train.csv.dvc` (`md5: d729f470c686f19682be3d26c103094c`, `size: 76432`)
- `data/raw/later.csv` -> tracked by `data/raw/later.csv.dvc` (`md5: 1483ea5a20b17032011518ee0b77097a`, `size: 22966`)
- `data/raw/holdout_features.csv` -> committed directly in Git as required by `STUDENT_HANDBOOK.md`
- `data/raw/.gitignore` ignores `/train.csv` and `/later.csv` so raw training/later files are never committed to Git.

Verify data integrity locally:
```powershell
dvc status
# Expected: Data and pipelines are up to date.
```

*(Because no external DVC remote is configured, collaborators obtaining the repository on a new machine place the original problem zip's `train.csv` and `later.csv` under `data/raw/` and run `dvc status` to confirm exact MD5 match.)*

---

## 8. Model Training & MLflow Experiment Tracking

Run Phase 5 training and tracking:
```powershell
$env:PYTHONPATH = "src"
python -m mp211.train
```

### Preprocessing & Modeling
Every candidate uses a leak-free `scikit-learn` `Pipeline` (`ColumnTransformer` with `remainder="drop"`):
- **Numeric (6):** `SimpleImputer(strategy="median")` -> `StandardScaler()`
- **Categorical (2):** `SimpleImputer(strategy="most_frequent")` -> `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`

### Measured v1 Candidate Results (`train_clean.csv`, 80/20 split & 5-fold CV, `random_state=42`)

| Model | MLflow Run ID | 5-Fold CV MAE (kg) | CV Std | Val MAE (kg) | Val RMSE (kg) | Val R² | Selected |
|---|---|---:|---:|---:|---:|---:|---|
| **`ridge` (`alpha=1.0`)** | `7080b80a5cb34d0dbe8431296dd6e767` | **`20.6720`** | `0.5297` | **`20.8744`** | **`27.2308`** | **`0.9273`** | **Yes (`v1`)** |
| `gradient_boosting` | `862618f47f7d4420a83731703c441d07` | `23.5651` | `0.7983` | `23.9380` | `29.7661` | `0.9131` | No |
| `hist_gradient_boosting` | `38f1456a635f4ed5ae530952e7f35f73` | `24.6117` | `0.7115` | `24.5412` | `31.1027` | `0.9051` | No |
| `random_forest` | `dd62bf0db74d4f7b9409ad71cecf707f` | `27.3757` | `0.8813` | `28.0582` | `35.5908` | `0.8757` | No |

### MLflow Tracking & Model Registry (`sqlite:///mlflow.db`)
- **Experiment:** `mp211_fishing_catch` (**5 runs total**: 4 v1 candidates + 1 v2 retrain run)
- **`data_sha256`:** logged in **every** run (`0faf352daec89cba65bd40f53b507344e2c4446a1940cb33469bca7c303ee1c4`)
- **Serialization:** `serialization_format="cloudpickle"` (MLflow 3.18.0 safe serialization)
- **Registered Model:** `mp211_catch_regressor`
  - **Version `1` (`v1`):** run `7080b80a5cb34d0dbe8431296dd6e767` (preserved intact)
  - **Version `2` (`v2`):** run `86736bcb71d54fb1a5c33c39b4b0b704` (**active `@champion` alias**)

---

## 9. Drift Monitoring, Per-Harbour MAE & Chronological v2 Retraining

Run Phase 10 monitoring and retraining:
```powershell
$env:PYTHONPATH = "src"
python -m mp211.monitoring
```

### A. 10-Bin PSI (`train_clean.csv` vs `later.csv`, `epsilon = 1e-6`)

| Numeric Feature | Bins | Zero Bins in `later.csv` | PSI | Status |
|---|---:|---:|---:|---|
| **`wave_height_m`** | 10 | 4 | **`5.2959`** | **Severe monsoon drift (`most_drifted_feature`)** |
| `water_temp_c` | 10 | 0 | `0.0739` | Stable |
| `distance_from_shore_km` | 10 | 0 | `0.0437` | Stable |
| `net_length_m` | 10 | 0 | `0.0370` | Stable |
| `trip_hours` | 10 | 0 | `0.0325` | Stable |
| `crew` | 10 | 0 | `0.0270` | Stable |

### B. Per-Harbour v1 MAE on `later.csv` (`n = 300`, Overall MAE = `50.8120 kg`)

| Harbour | Rows | v1 MAE (kg) | Mean Error (`pred - actual`) |
|---|---:|---:|---:|
| `North Jetty` | 94 | `28.7167` | `+14.7934` |
| `South Jetty` | 86 | `36.2904` | `+25.1490` |
| **`Lagoon`** | **120** | **`78.5272`** | **`-64.2599` (`worst_served_group`)** |

### C. Chronological 70/30 Split, v2 Retraining & Promotion Gate
- Sorted `later.csv` by `(date, record_id)`:
  - First 70% (retraining addition): **210 rows** (`2026-07-01` to `2026-08-13`)
  - Last 30% (held-out check set): **90 rows** (`2026-08-13` to `2026-08-31`) — zero rows leaked into v2 training
- Retrained **v2** (`Ridge(alpha=1.0)`, identical preprocessing) on `train_clean.csv` (1,000) + first 70% of `later.csv` (210) = **1,210 rows**.
- Evaluated both models on the exact same final 90 rows:
  - `mae_v1_on_check`: **`53.7256 kg`**
  - 5% promotion threshold (`0.95 × 53.7256`): **`51.0394 kg`**
  - `mae_v2_on_check`: **`49.5223 kg`** (**`7.82%` MAE reduction**)
- **Decision:** **`promote`** -> Version `2` registered in `mp211_catch_regressor`, `@champion` alias updated to `2`, and `models/model.joblib` updated to match `@champion` (`max |diff| = 0.0`).

---

## 10. Holdout Predictions

Run Phase 11 batch inference using `models:/mp211_catch_regressor@champion` (Version `2`):
```powershell
$env:PYTHONPATH = "src"
python -m mp211.predict
```

- **Output file:** `predictions/holdout_predictions.csv`
- **Schema:** exactly two columns `record_id,prediction` (no CSV index), 251 lines (1 header + **250 predictions** for `R50001`–`R50250`)
- **Independent validation (`reports/holdout_predictions_report.json`):** `passed: true`, `0` missing/duplicate IDs, `0` NaN/Inf values, `0` negative values (`min: 42.1479`, `median: 275.3218`, `mean: 268.2293`, `max: 485.3998 kg`).

---

## 11. FastAPI Service & Structured JSON Logging

Start the prediction API locally:
```powershell
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### Endpoints & Client Validation Rules
- `GET /health` returns HTTP `200` with `{"status": "ok"}` once the champion model is loaded. It returns HTTP `503` while the model is unavailable.
- `POST /predict` -> expects exact 8 fields (`ConfigDict(extra="forbid")`), enforcing:
  - `wave_height_m <= 5` (`Field(..., le=5)`) — rejects `> 5` with HTTP `422` before model inference
  - `trip_hours >= 1.5` (`Field(..., ge=1.5)`) — rejects `< 1.5` with HTTP `422` before model inference
- **Logging:** Python `logging` writes **one JSON line per prediction to `stdout`** (`event`, `endpoint`, `status_code`, `boat`, `harbour`, `predicted_catch_kg`, `latency_ms`, `timestamp`) with zero file handlers and zero personal customer data.

### Example Requests

```bash
# Health check
curl http://localhost:8000/health

# Valid prediction
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "trip_hours": 10.5,
    "distance_from_shore_km": 25.0,
    "crew": 7,
    "wave_height_m": 1.5,
    "water_temp_c": 27.0,
    "net_length_m": 800,
    "boat": "motorised",
    "harbour": "North Jetty"
  }'
# Expected response (v2 @champion): {"catch_kg": 371.1066, "prediction": 371.1066}

# Invalid wave height (> 5) -> HTTP 422
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "trip_hours": 10.5,
    "distance_from_shore_km": 25.0,
    "crew": 7,
    "wave_height_m": 5.5,
    "water_temp_c": 27.0,
    "net_length_m": 800,
    "boat": "motorised",
    "harbour": "North Jetty"
  }'
```

---

## 12. Automated Tests (`pytest`)

Run the full test suite (all tests run without DVC-ignored raw `train.csv` or `later.csv` files):

```powershell
pytest -v
```

- **Current verified local result:** **29 passed, 0 failed** across `test_data.py` (3), `test_model.py` (3), `test_api.py` (13, using FastAPI `TestClient`), `test_monitoring.py` (7), and `test_predict.py` (3).

---

## 13. Docker Build & Run

Build and run the containerized FastAPI service (`python:3.12-slim`, dependencies cached before app code):

```bash
docker build -t mp211-api:1.0 .
docker run --rm -p 8000:8000 mp211-api:1.0
```

Verified locally with the final `v2` `@champion` model embedded: `/health` returns `200 {"status": "ok"}`, `/predict` returns `200 {"catch_kg": 371.1066, "prediction": 371.1066}`, invalid payloads return `422`, and `docker logs` prints valid single-line JSON to `stdout`.

---

## 14. Kubernetes Manifests

Kubernetes manifests are provided under `k8s/` matching `PROBLEM.md` Section 6:

- **`k8s/deployment.yaml`:** Deployment `mp211-api`, `replicas: 4`, image `mp211-api:1.0`, container port `8000`, `readinessProbe` (`HTTP GET /health`, `initialDelaySeconds: 5`), `livenessProbe` (`HTTP GET /health`, `initialDelaySeconds: 20` > readiness), Pod labels `app: mp211-api`.
- **`k8s/service.yaml`:** `ClusterIP` Service `mp211-svc`, port `80` -> `targetPort: 8000`, selector `app: mp211-api` (matching Deployment Pod labels).

> **Note:** Per `STUDENT_HANDBOOK.md` Section 9, **no live Kubernetes cluster deployment is required** for this assignment; the validated manifest files themselves are what is evaluated.

To apply on a cluster where `mp211-api:1.0` is available:
```bash
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
```

---

## 15. GitHub Actions CI

`.github/workflows/ci.yml` begins with `on:` (triggers on `push` and `pull_request`), sets up Python `3.12` on `ubuntu-latest`, installs pinned `requirements.txt`, and executes `pytest -v`.

> **Status note:** Local YAML syntax (PyYAML + YAML 1.2) and local `pytest -v` (29/29) are verified. An actual GitHub Actions cloud run has **not yet been triggered** because no remote repository has been pushed yet.

---

## 16. Reproducibility & Limitations

### Rebuild the registry on a fresh clone

The committed `mlflow.db` records the original runs and aliases. Its model artifact paths belong to the machine that trained those runs. With the pinned dependencies installed, rebuild the registry using the group's original ZIP and a new destination directory.

```bash
python scripts/rebuild_registry.py "/path/to/G147_MP211.zip" "../g147-rebuild"
```

The command checks the three CSV checksums, then runs cleaning, training, monitoring, and holdout prediction in the new directory. It generates `mlflow.db`, the model artifacts, and `predictions/holdout_predictions.csv`. The prediction step loads the rebuilt `@champion` and checks that it agrees with `models/model.joblib`.

Keep the rebuilt registry at that path because MLflow records absolute artifact paths. The directory contains the original course data. Keep it local and use a new destination if you need to rebuild again.

- **Reproducibility:** Every pipeline stage reads configurable paths, hyperparameters, PSI bin counts, and split ratios from `params.yaml` via `yaml.safe_load`, fixes `random_state: 42`, pins all library versions in `requirements.txt`, records exact raw CSV SHA-256 hashes (`data_sha256`) in every MLflow run, and tracks raw data hashes in `.dvc` files.
- **Current limitations:**
  1. **Monsoon harbour interaction:** While `v2` (`Ridge`) met the 5% promotion gate (`-7.82%` MAE), `Lagoon` behaves differently from open-sea harbours during heavy monsoon waves; a future `v3` model with `harbour × wave_height_m` interaction features could further reduce subgroup error.
  2. **Local DVC only:** No external DVC remote storage URL is configured by design.
  3. **No live Kubernetes cluster deployment:** Only manifest YAML/schema validation was performed locally.
  4. **Pending GitHub publication:** Creating the public group repository, pushing commits from all four members' genuine GitHub accounts, confirming a green GitHub Actions run, and submitting the individual forms are external steps still pending.
