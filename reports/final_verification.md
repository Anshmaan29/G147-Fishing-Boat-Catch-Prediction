# Final Verification & Assignment Audit Report — `G147_MP211`

- **Course:** SCSE3040 — MLOps Mini Project (Batch 42, Faculty: Ravi Pratap)
- **Group ID:** `G147` (`S24CSEU0464` SanskarGupta, `S24CSEU0458` SanchitKukreja, `S24CSEU0637` ANSHMAANSINGH, `S24CSEU0477` Satvikyadav)
- **Problem ID:** `MP211` — Fishing Boat Catch Prediction (Kochi)
- **Audit Scope:** Local end-to-end verification prior to GitHub publication (no remote configured, nothing pushed).
- **Machine-Readable Companion:** `reports/final_verification.json`

---

## 1. 15-Point Assignment Audit Checklist

| # | Area | Status | Verified Evidence |
|---:|---|---|---|
| 1 | Repository layout & required files | **PASS** | All 28 handbook-required files verified present (`README.md`, `requirements.txt`, `params.yaml`, `src/mp211/*.py`, `tests/test_*.py`, `data/raw/*.dvc`, `data/raw/holdout_features.csv`, `.dvc/config`, `mlflow.db`, `app/main.py`, `models/model.joblib`, `Dockerfile`, `.dockerignore`, `.github/workflows/ci.yml`, `k8s/*.yaml`, `reports/findings.yaml`, `predictions/holdout_predictions.csv`). |
| 2 | `README.md` project & group info | **PASS** | Contains project title, `G147`, `MP211`, all 4 enrolment numbers & names from `GROUP.md`, architecture, setup, commands, all 7 findings, model/monitoring/holdout results, and limitations. |
| 3 | Dependency pins | **PASS** | `requirements.txt` contains 13 exact `==` pinned cross-platform packages; `requirements-dev.txt` pins `dvc==3.67.1`. |
| 4 | `params.yaml` loaded via `yaml.safe_load` | **PASS** | `src/mp211/utils.py::load_params()` uses `yaml.safe_load` and drives `data.py`, `train.py`, `monitoring.py`, `predict.py`, and `app/main.py`. |
| 5 | Data-quality audit & cleaning | **PASS** | Programmatically audited all 7 issues (3 present: `leaking_column=kg_sold_at_auction`, `target_typos=8`, `spelling_variants=boat/3`; 4 absent with `false`/`null`). Generated `data/processed/train_clean.csv` (`1000 × 11`, 0 nulls) and `reports/data_audit.json`; `reports/findings.yaml` complete with zero unexpected `null`s. |
| 6 | DVC tracking & original data integrity | **PASS** | `dvc status`: `Data and pipelines are up to date.`; `train.csv.dvc` (`md5: d729f470c686f19682be3d26c103094c`, `76432` B) and `later.csv.dvc` (`md5: 1483ea5a20b17032011518ee0b77097a`, `22966` B) verified; `train.csv` & `later.csv` gitignored; `holdout_features.csv` tracked in Git; all 3 raw CSV SHA-256 hashes unchanged. |
| 7 | Training pipeline & MLflow experiment | **PASS** | `sqlite:///mlflow.db` committed; experiment `mp211_fishing_catch` holds 5 runs (4 `v1` candidates + 1 `v2` retrain), every run logging `data_sha256` and MAE metrics; `v1` winner `Ridge(alpha=1.0)` (`cv_mae_mean=20.6720`, `val_mae=20.8744`, `run_id=7080b80a5cb34d0dbe8431296dd6e767`). |
| 8 | Registered `v1`/`v2` models & `@champion` alias | **PASS** | Model `mp211_catch_regressor` has **Version 1** (`v1` intact, `run_id=7080b80a5cb34d0dbe8431296dd6e767`) and **Version 2** (`v2` promoted, `run_id=86736bcb71d54fb1a5c33c39b4b0b704`, active `@champion` alias). `models/model.joblib` matches `models:/mp211_catch_regressor@champion` (`max |diff| = 0.00e+00`). |
| 9 | FastAPI `/health`, `/predict`, Pydantic rules & JSON logs | **PASS** | `app/main.py` exposes `GET /health -> {"status": "ok"}` and `POST /predict` (exact 8 fields, `ConfigDict(extra="forbid")`, `wave_height_m <= 5`, `trip_hours >= 1.5` -> HTTP `422` before reaching model), emitting 1 JSON line per prediction on `stdout` (zero `FileHandler`, zero personal fields). |
| 10 | Automated `pytest` suite & `TestClient` | **PASS** | `pytest -v`: **29 passed, 0 failed** across 5 test modules (`test_api.py` uses FastAPI `TestClient`); zero reads from DVC-ignored `train.csv` or `later.csv`. |
| 11 | Docker build & runtime checks (`v2` champion) | **PASS** | Rebuilt `mp211-api:1.0` (`sha256:6b7088cf2286...`, `python:3.12-slim`, cached `requirements.txt` layer, `EXPOSE 8000`, `uvicorn` on `0.0.0.0:8000`). Live container returned `200 /health`, `200 /predict=371.1066` (exact `v2` match, distinct from `v1=371.8951`), `422` on invalid inputs, valid stdout JSON logs; temporary container removed. |
| 12 | GitHub Actions CI workflow | **NOT YET VERIFIED** | **Local validation PASS:** `.github/workflows/ci.yml` starts with `on:`, triggers on `push`/`pull_request`, uses Python `3.12`, installs `requirements.txt`, runs `pytest -v` (PyYAML & YAML 1.2 valid). **Cloud Actions run NOT YET VERIFIED** until pushed to GitHub. |
| 13 | Kubernetes Deployment & Service manifests | **PASS** | `k8s/deployment.yaml` (`mp211-api`, `replicas: 4`, `mp211-api:1.0`, port `8000`, readiness `5s` & liveness `20s` on `/health`) and `k8s/service.yaml` (`mp211-svc`, `ClusterIP`, `80 -> 8000`, matching selector `app: mp211-api`) validated via PyYAML & YAML 1.2. **Live cluster deployment: NOT APPLICABLE** (not required by handbook). |
| 14 | PSI monitoring, harbour MAE, `v2` retraining & promotion | **PASS** | 10-bin PSI (`epsilon=1e-6`): `most_drifted_feature="wave_height_m"` (`5.2959`, 4 zero bins protected); `worst_served_group="Lagoon"` (`v1` MAE `78.5272 kg`); chronological 70/30 check (`210`/`90` rows, zero eval leakage): `v1=53.7256` -> `v2=49.5223` (`-7.82%`, `<= 0.95 * v1 = 51.0394`) -> `decision="promote"`. |
| 15 | Holdout predictions schema & full coverage | **PASS** | `predictions/holdout_predictions.csv` read back independently: exact columns `record_id,prediction`, `250` unique ordered IDs (`R50001`–`R50250`), `0` nulls/NaNs/Infs/negatives (`min=42.1479`, `median=275.3218`, `mean=268.2293`, `max=485.3998`), generated by `@champion` Version `2` without any holdout target usage. |

---

## 2. Original Raw CSV Integrity (Unchanged Byte-for-Byte)

| File | Original SHA-256 | Current Verified SHA-256 | Status |
|---|---|---|---|
| `data/raw/train.csv` | `0faf352daec89cba65bd40f53b507344e2c4446a1940cb33469bca7c303ee1c4` | `0faf352daec89cba65bd40f53b507344e2c4446a1940cb33469bca7c303ee1c4` | **PASS** |
| `data/raw/later.csv` | `28736cc4a8d193545f91fb32a6ccd9d1792d351bcb00317205f4ae4bc3283fe9` | `28736cc4a8d193545f91fb32a6ccd9d1792d351bcb00317205f4ae4bc3283fe9` | **PASS** |
| `data/raw/holdout_features.csv` | `0e3507091e050c007aafe720160285f677d81faeec7dd36896df3f72d93fe306` | `0e3507091e050c007aafe720160285f677d81faeec7dd36896df3f72d93fe306` | **PASS** |

---

## 3. Remaining External Submission Blockers (Require User / Team Action)

| Blocker | Status | Required Action Before Submission |
|---|---|---|
| Public GitHub repository & private-browser verification | **NOT YET VERIFIED** | Create the public group repository, add all four members as collaborators, push commits, and open the URL in a logged-out/private window. |
| Green GitHub Actions CI run | **NOT YET VERIFIED** | After pushing to GitHub, open the **Actions** tab and confirm `MP211 CI` completes with a green tick before filling the submission form. |
| Individual commits from all 4 group members | **NOT YET VERIFIED** | Local commits so far are solely under `Sanchit Kukreja <ksanchit778899@gmail.com>`. The other three group members must contribute genuine commits from their own GitHub accounts. |
| Individual submission forms | **NOT YET VERIFIED** | Every group member must individually submit the Bennett form using the **exact same public repository link** before **Sun 29 Nov 2026, 11:59 PM**. |
| Unstaged local edit in `PROBLEM.md` | **PRESERVED** | One trailing two-space line at line 119 remains unstaged per your instructions; decide whether to discard (`git checkout -- PROBLEM.md`) prior to publishing. |
