# CONTINUE.md — MP080 / G170 — Stage 2 (model lead) hand-off

Paste this file into a new chat if the limit runs out. Say:
*"Continue from CONTINUE.md. Start at the first unchecked item in section 6."*
Also attach: `src/mp080/train.py`, `params.yaml`, and the error text if something failed.

Last updated: Wed 25 Nov 2026.

## 1. Who does what (important)
- Course project SCSE3040 MLOps, group **G170**, problem **MP080 — Cold Storage Spoilage (Nagpur)**. Predict `spoilage_pct` (regression), scored by **MAE**.
- Repo: https://github.com/YashasviParashar/SCSE3040-G170-MP080 (public). Local folder: `E:\Download\MLOps project`.
- Members: Rakshita (S24CSEU0311), Rishabh Jain (0324), Ayushika Verma (0362), Yashasvi Parashar (0234), Md Shadab Khan Iqbal (0275).
- Handbook roles: **Data lead** = DVC, the seven data checks, cleaning code, `findings.yaml` data part (**Stage 1, another member, NOT mine**). **Model lead** = training, MLflow tracking and registry, holdout prediction (**Stage 2 = my part, nothing more**).
- Do NOT edit Stage 1 files: `clean_data.py`, `inspect_data.py`, `data/*.dvc`, `data/.gitignore`, `.gitignore`, `README.md`, the `data_issues` part of `findings.yaml`.
- Deadline: handbook says on or before **29 Nov 2026** = 3 timely marks; grace period 30 Nov to 4 Dec = 2 marks. Every member fills the form with the same repo link. Viva for each member separately.

## 2. What went wrong earlier and how it was undone
An earlier chat session rebuilt Stage 1 (checks, cleaning, layout fix) although it belongs to the data lead, and moved `.dvc` files and `findings.yaml`. Nothing was committed or pushed. `stage2_setup.ps1` restored those files from git (`git restore`), deleted the rebuilt Stage 1 files, and installed Stage 2 only. Never run `setup_all.ps1`, `fix_repo_layout.ps1` or `run_stage1.ps1` again (they are gone).

## 3. Facts about the repo (last seen commit cf9ac37)
- GitHub and the local folder had only the early Stage 1 draft: `clean_data.py` (fixes only crop spelling, reads `data/train.csv`, writes `data/train_clean.csv`), `inspect_data.py`, root `findings.yaml` with `data_issues` still empty, `.dvc` files inside `data/`.
- The local branch is **`master`**, GitHub's is **`main`**: push with `git push origin HEAD:main` (not `git push origin main`).
- Real `findings.yaml` format (from the course zip): `data_issues` uses `present/column/group_value/factor/count/start_date/end_date/true_levels`; `tracking` has `experiment_name, best_run_id, registered_model_name, champion_version` (that is my part).
- Original `train.csv`: SHA-256 `7a62916a32059adb8394d33d54545f9cad125162f1d31652ee3ba0c305a5e895`, MD5 `713c06d6d0647239db830b2836fa8ef9`, 68,644 bytes, 1000 rows. Never open or save it in Excel. The CSVs are not committed.

## 4. Stage 2 — what it must deliver (handbook sections 6, 8, 11-E)
- `mlflow.db` in the repo root, committed: **3+ runs**, each with param `data_sha256` (SHA-256 of the ORIGINAL train.csv) and a metric containing `mae`; a registered model; alias **`champion`** on version 1 (version 2 comes in Stage 4).
- `models/model.joblib` (the service loads it in Stage 3), tests, `findings.yaml -> tracking` filled with MY run id.
- Hard rule from the handbook: numbers must come from running the code on my own data; I must be able to explain and change `train.py` live in the viva.

## 5. Files that are mine (Stage 2 only)
```
src/mp080/__init__.py, config.py, train.py    train.py reads the CLEANED csv, 5 MLflow runs, v1 = lowest 5-fold CV MAE
tests/test_train.py                           5 tests, synthetic data (no CSV needed); the MLflow one needs the installed venv
params.yaml, requirements.txt, pytest.ini     settings (training.runs lists the 5 runs), pinned libraries
run_stage2.ps1 / .bat                         venv + install + tests + training (-Reset starts from zero)
commit_stage2.ps1                             commits ONLY these files, asks "yes", pulls --rebase, pushes
```
`params.yaml`, `requirements.txt` and `src/mp080/__init__.py` are shared files: if the data lead also creates them, merge by hand (keep both sets of keys / libraries; the package name must be one).

## 6. Checklist (first unchecked item = where to restart)
- [x] Stage 2 code written (train.py, config.py, params.yaml, tests, scripts)
- [x] `stage2_setup.ps1` run: Stage 1 changes undone, Stage 2 files in place
- [ ] Original `data\train.csv` present (setup copies it from the course zip; MD5 must equal 713c06d6...)
- [ ] Data lead has pushed her FINAL cleaning code; `git pull origin main`; her cleaning produces `data\train_clean.csv` (896 rows expected, no `spoilage_pct` above 50, 3 crops, Chamber 2 power cuts in hours, stuck-sensor rows removed). If her file is named/located differently, change `data.train_clean` in params.yaml or run `python -m mp080.train --data <path>`.
- [ ] `run_stage2.ps1` finishes: 5 runs, v1 @champion, `models\model.joblib`, tracking lines written
- [ ] `commit_stage2.ps1` run (commit from MY GitHub account) and push
- [ ] Check GitHub: commit visible under my name; `mlflow.db` there
- [ ] I can explain: why v1 = lowest CV MAE, the pipeline (one-hot + passthrough), `data_sha256`, how `champion` is set

If `train_clean.csv` fails the check, `train.py` lists what is still dirty (target typos, unit mix-up, spelling) and stops. That message is for the data lead; do not fix the data in Stage 2.

## 7. Commands (PowerShell, in `E:\Download\MLOps project`)
```powershell
powershell -ExecutionPolicy Bypass -File .\run_stage2.ps1            # tests, then train + register v1
powershell -ExecutionPolicy Bypass -File .\run_stage2.ps1 -Reset     # start over (deletes mlflow.db, mlruns)
.\.venv\Scripts\python.exe -m mlflow ui --backend-store-uri sqlite:///mlflow.db   # look at runs: http://127.0.0.1:5000
powershell -ExecutionPolicy Bypass -File .\commit_stage2.ps1         # commit + push Stage 2 files
git pull origin main                                                 # get the data lead's pushed work
```
Re-running training without `-Reset` stops on purpose (model already registered); version 2 is created in Stage 4.

## 8. Later stages (other members unless assigned to me)
- **Stage 3 (service lead / ops lead):** `app/main.py` FastAPI `POST /predict` with exactly storage_days, temp_set_c, humidity_pct, power_cuts_hours, bag_weight_kg, door_openings_per_day, crop, chamber; pydantic `Field(..., le=350)` for storage_days and `Field(..., ge=20)` for bag_weight_kg (422 on bad input); `GET /health` -> `{"status": "ok"}`; JSON logging; a TestClient test; Dockerfile + `.dockerignore`, image `mp080-api:1.0`; `.github/workflows/ci.yml` (on push, pytest, green run); `k8s/deployment.yaml` (`mp080-api`, 3 replicas, port 8000, readiness + liveness on /health, liveness waits longer) and `k8s/service.yaml` (`mp080-svc`, port 80 -> 8000, matching selector).
- **Stage 4:** PSI (10 bins) per numeric column, cleaned train vs later.csv; v1 MAE on later.csv per chamber; sort later.csv by date, v2 = train + first 70%, compare on last 30%, promote only if v2 MAE is at least 5% lower (then v2 gets `@champion`); `predictions/holdout_predictions.csv` (`record_id,prediction`, 250 rows); finish `findings.yaml`; self-check (handbook section 13); every member fills the form with the same link.
- Heads-up (verify with code): later.csv has longer storage times than train, so tree models may under-predict; a linear model may hold up better.
