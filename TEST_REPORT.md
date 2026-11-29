# Final Test Report: MP080 Cold Storage Spoilage (G170)

**Tester:** Md Shadab Iqbal Khan (S24CSEU0275)
**Date:** 29 Nov 2026
**Tested commit:** `4583cf1` (after Stage 4 was merged)
**Scope:** an end-to-end check of Stages 1 to 4 after the whole pipeline was built, against `PROBLEM.md` and `STUDENT_HANDBOOK.md`.

My own automated checks are in `tests/test_final_checks.py`. They use only files that are committed to git, so they also run in GitHub Actions.

## Environment

- macOS (Apple Silicon) with Python 3.13.15 in a fresh venv, installed from the repo's pinned `requirements.txt`
- Docker 29.9 through Colima
- Repo cloned fresh from GitHub. The DVC data is not on GitHub (there is no DVC remote), so the checks that need the CSVs are marked below.

## Summary

| Area | Result |
|---|---|
| Existing test suite (`tests/test_api.py`, `tests/test_train.py`) | **11 / 11 passed** |
| New final checks (`tests/test_final_checks.py`) | **12 passed, 1 skipped** (skipped because the data was not pulled) |
| Live API on uvicorn (9 requests) | All required behaviour correct |
| Docker image `mp080-api:1.0` | Builds and runs, and answers correctly inside the container |
| Kubernetes YAML | Matches every value in the spec |
| GitHub Actions | Last 4 runs green, the latest on `4583cf1` |

## Stage 1: repo, DVC, data problems

| Check | Result |
|---|---|
| `train.csv`, `later.csv` and `holdout_features.csv` tracked by `.dvc` files (md5 present), with the CSVs git-ignored | Pass |
| `findings.yaml` answers all 7 data problems with a true/false `present` | Pass |
| `findings.yaml` (root) and `reports/findings.yaml` are identical | Pass |
| Re-run `src/mp080/data_checks.py` on the raw `train.csv` | Pending: needs the data from the course zip |

## Stage 2: cleaning, MLflow, tests

| Check | Result |
|---|---|
| `mlflow.db` has 6 runs in experiment `mp080-spoilage` (5 model settings plus the v2 retrain) | Pass |
| `best_run_id` in findings (`de56f94b...`, ridge, CV MAE 0.393) exists in the db | Pass |
| Registered model `mp080-spoilage-model` has 2 versions, and `@champion` points to v2 | Pass |
| `models/model.joblib` (served by the API) gives the same predictions as the registry `@champion` | Pass (test sample: 9.2815) |
| The leaking column `spoilage_found_at_unloading` is not a model input (it uses the 8 request fields only) | Pass |
| Re-run the cleaning (`clean.py`) and training from the raw data | Pending: needs the data |

## Stage 3: API, Docker, CI, Kubernetes

**Live API tests** (uvicorn locally; then the same tests against the Docker container):

| Request | Expected | Got |
|---|---|---|
| `GET /health` | `{"status":"ok"}` | Pass |
| Valid lot | 200 + prediction | 200, 9.28 |
| `storage_days` = 350 (edge) | 200 | 200 |
| `storage_days` = 351 | 422 | 422 |
| `bag_weight_kg` = 20 (edge) | 200 | 200 |
| `bag_weight_kg` = 19.9 | 422 | 422 |
| Missing `crop` | 422 | 422 |
| Extra field `spoilage_found_at_unloading` | 422 | 422 (`extra="forbid"`) |
| Every prediction writes one JSON log line to stdout | yes | Pass, e.g. `{"event": "prediction", "prediction": 9.28}` |

**Docker:** `docker build -t mp080-api:1.0 .` succeeded (201 s, 1.35 GB). The container holds only `app/`, `models/model.joblib` and `requirements.txt`, so `.dockerignore` works, and port 8000 answered correctly.

**Kubernetes:** Deployment `mp080-api`, Service `mp080-svc`, 3 replicas, image `mp080-api:1.0`, container port 8000, service 80 -> 8000, selectors match the pod labels, readiness and liveness probes both on `/health`, and liveness waits longer (30 s vs 5 s). All pass.

**CI:** `.github/workflows/ci.yml` runs on push and pull_request, installs the pinned requirements and runs pytest. The last runs are green.

## Stage 4: drift, retraining, holdout

| Check | Result |
|---|---|
| PSI given for all 6 numeric columns | Pass |
| `most_drifted_feature` = the column with the highest PSI (`storage_days`, 6.59) | Pass |
| `worst_served_group` = the chamber with the highest v1 MAE (Chamber 2, 5.05) | Pass |
| Promotion rule: v2 1.344 vs v1 2.012, which is 33% lower (at least 5%), so **promote**, and the champion is v2 | Pass, the decision follows the rule |
| `predictions/holdout_predictions.csv`: exactly `record_id,prediction`, 250 unique rows, no blanks, values in 5.4 to 18.9 % | Pass |
| Every holdout `record_id` has a prediction | Pending: needs `holdout_features.csv` |
| Re-run `stage4.py` and compare the PSI/MAE numbers | Pending: needs the data |

## Observations (not failures)

These are not required by `PROBLEM.md`, but they could matter for the client:

1. **Unknown categories are accepted.** `crop: "mango"` returns 200 with a prediction. The model silently treats it as an unseen category. A `Literal["potato","onion","apple"]` type on `crop` and `chamber` would reject it with 422.
2. **Negative values are accepted.** `storage_days: -5` returns 200. The client's rule only sets an upper limit (<= 350), so this is allowed, but `ge=0` would be safer.
3. **Docker image size.** The 1.35 GB is mostly MLflow from `requirements.txt`, which the API does not need at runtime. A separate serving requirements file would make the image much smaller.
4. **No DVC remote.** A fresh clone cannot run `dvc pull`, so the data checks can only be reproduced with the original course zip.

## How to re-run

```bash
pip install -r requirements.txt
python -m pytest -v                      # all tests, including tests/test_final_checks.py
uvicorn app.main:app --port 8000         # then curl /health and /predict
docker build -t mp080-api:1.0 . && docker run -p 8000:8000 mp080-api:1.0
```
