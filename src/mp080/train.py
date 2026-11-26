"""Stage 2: train candidate models, track them with MLflow, register the best one.

    python -m mp080.train            (run from the repo root)

What happens:
  1. the CLEANED training table (made by the data lead's cleaning code, params.yaml ->
     data.train_clean) is read and checked; the original train.csv is only used for its SHA-256
  2. every entry in params.yaml -> training.runs becomes one MLflow run
     (params, data_sha256, mae_cv, mae_train, the model itself)
  3. the run with the lowest mae_cv is registered as version 1 of the model
     and gets the alias "champion"
  4. the champion is saved to models/model.joblib (the service loads this file)
  5. the tracking part of findings.yaml is filled in with YOUR run id (comments are kept)
"""
import argparse
import hashlib
import os
import re
import shutil
import sys

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (GradientBoostingRegressor, HistGradientBoostingRegressor,
                              RandomForestRegressor)
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .config import ROOT, load_params, resolve, resolve_first

MODELS = {
    "LinearRegression": LinearRegression,
    "Ridge": Ridge,
    "RandomForestRegressor": RandomForestRegressor,
    "GradientBoostingRegressor": GradientBoostingRegressor,
    "HistGradientBoostingRegressor": HistGradientBoostingRegressor,
}
TRACKING_URI = "sqlite:///mlflow.db"          # a file in the repo root (handbook section 8)


def sha256_of(path):
    """SHA-256 of the ORIGINAL file bytes (what the marking tool compares)."""
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def feature_columns(params):
    cols = params["columns"]
    categorical = [c for c in cols["text_columns"]]
    return list(cols["numeric_features"]), categorical


def build_pipeline(model_name, model_params, numeric, categorical, random_state=42):
    """Raw columns in -> prediction out (one-hot for text, numbers pass through)."""
    cls = MODELS[model_name]
    kwargs = dict(model_params)
    if "random_state" in cls().get_params():
        kwargs.setdefault("random_state", random_state)
    pre = ColumnTransformer(
        [("text", OneHotEncoder(handle_unknown="ignore"), categorical)],
        remainder="passthrough")
    pipe = Pipeline([("pre", pre), ("model", cls(**kwargs))])
    return pipe


def cv_mae(model_name, model_params, X, y, numeric, categorical, folds=5, seed=42):
    """Mean and std of the MAE over shuffled K folds."""
    scores = []
    for tr, te in KFold(folds, shuffle=True, random_state=seed).split(X):
        pipe = build_pipeline(model_name, model_params, numeric, categorical, seed)
        pipe.fit(X.iloc[tr], y.iloc[tr])
        scores.append(mean_absolute_error(y.iloc[te], pipe.predict(X.iloc[te])))
    return float(np.mean(scores)), float(np.std(scores))


def validate_clean(df, params):
    """Return a list of problems if the table does not look like cleaned data (empty list = fine).
    This does NOT clean anything; cleaning is the data lead's job."""
    c, v = params["columns"], params["validation"]
    numeric, text = c["numeric_features"], c["text_columns"]
    need = numeric + text + [c["target"]]
    missing = [x for x in need if x not in df.columns]
    if missing:
        return [f"columns missing in the cleaned file: {missing}"]
    problems = []
    if df[need].isna().any().any():
        problems.append("empty values (NaN) in the model columns")
    n_big = int((df[c["target"]] > v["max_target"]).sum())
    if n_big:
        problems.append(f"{n_big} rows have {c['target']} above {v['max_target']} (target typos not fixed?)")
    for col in text:
        n = df[col].nunique()
        if n > v["max_text_levels"]:
            problems.append(f"'{col}' has {n} different values, expected at most {v['max_text_levels']} "
                            f"(spelling variants not fixed?)")
    for col in numeric:
        pos = df[df[col] > 0]
        meds = pos.groupby(c["group"])[col].median()
        if len(meds) > 1 and meds.min() > 0 and meds.max() / meds.min() > v["max_group_ratio"]:
            problems.append(f"'{col}' differs {meds.max() / meds.min():.0f}x between {c['group']} values "
                            f"(unit mix-up not fixed?)")
    return problems


def find_original_train(params):
    path = resolve_first(params["data"]["train_raw"])
    if path is None:
        raise SystemExit("The original train.csv was not found (looked in: "
                         f"{params['data']['train_raw']}). Copy the file from the course zip there; "
                         "do not open or save it in Excel.")
    return path


def run_training(clean, params, data_sha256, tracking_uri=TRACKING_URI):
    """Track every candidate, register the best as v1, set @champion. Returns a summary dict."""
    tcfg = params["training"]
    numeric, categorical = feature_columns(params)
    features = numeric + categorical
    X, y = clean[features], clean[params["columns"]["target"]]
    name = tcfg["registered_model_name"]

    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()
    if client.search_registered_models(filter_string=f"name = '{name}'"):
        raise SystemExit(f"'{name}' is already registered. Version 2 is made in Stage 4 "
                         f"(retraining). To start over: python -m mp080.train --reset")
    mlflow.set_experiment(tcfg["experiment_name"])

    results = []
    for spec in tcfg["runs"]:
        with mlflow.start_run(run_name=spec["name"]) as run:
            mlflow.log_params({"model": spec["model"], **spec["params"],
                               "data_sha256": data_sha256, "n_rows": len(clean),
                               "features": ",".join(features), "cv_folds": tcfg["cv_folds"]})
            mean_mae, std_mae = cv_mae(spec["model"], spec["params"], X, y, numeric,
                                       categorical, tcfg["cv_folds"], tcfg["random_state"])
            final = build_pipeline(spec["model"], spec["params"], numeric, categorical,
                                   tcfg["random_state"]).fit(X, y)
            mlflow.log_metrics({"mae_cv": mean_mae, "mae_cv_std": std_mae,
                                "mae_train": float(mean_absolute_error(y, final.predict(X)))})
            info = mlflow.sklearn.log_model(final, name="model", serialization_format="cloudpickle")
            results.append({"name": spec["name"], "run_id": run.info.run_id, "mae_cv": mean_mae,
                            "model_uri": info.model_uri, "pipeline": final})

    best = min(results, key=lambda r: r["mae_cv"])
    mv = mlflow.register_model(best["model_uri"], name)            # first registration = version 1
    client.set_registered_model_alias(name, "champion", mv.version)
    client.set_tag(best["run_id"], "role", "v1 champion")

    model_path = resolve(tcfg["model_file"])
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best["pipeline"], model_path)
    return {"results": results, "best": best, "version": int(mv.version), "model_path": model_path}


def fill_tracking(path, tcfg, best_run_id, version):
    """Fill the 4 values of the `tracking:` block in findings.yaml. Only those lines change:
    comments, line endings and all other sections (data part, monitoring) stay as they are.
    Returns the number of lines changed."""
    values = {"experiment_name": f'"{tcfg["experiment_name"]}"', "best_run_id": f'"{best_run_id}"',
              "registered_model_name": f'"{tcfg["registered_model_name"]}"',
              "champion_version": str(int(version))}
    with open(path, encoding="utf-8", newline="") as f:
        lines = f.read().splitlines(keepends=True)
    in_block, changed = False, 0
    for i, line in enumerate(lines):
        if re.match(r"^tracking:\s*(#.*)?$", line.rstrip("\r\n")):
            in_block = True
            continue
        if in_block:
            if line.strip() and not line[0].isspace():
                break                                           # next top-level key
            m = re.match(r"^(\s+)(\w+):[ \t]*(?:null|~|\"[^\"]*\"|'[^']*'|[^\s#]+)?([ \t]*#.*?)?(\r?\n?)$", line)
            if m and m.group(2) in values:
                lines[i] = f"{m.group(1)}{m.group(2)}: {values[m.group(2)]}{m.group(3) or ''}{m.group(4)}"
                changed += 1
    if changed:
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write("".join(lines))
    return changed


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", help="cleaned training csv (default: params.yaml -> data.train_clean)")
    ap.add_argument("--reset", action="store_true",
                    help="delete mlflow.db, mlruns/ and mlartifacts/ first, then train from scratch")
    ap.add_argument("--no-validate", action="store_true", help="skip the 'does it look cleaned' checks")
    args = ap.parse_args(argv)

    os.chdir(ROOT)                                   # mlflow.db lives in the repo root
    params = load_params()
    if args.reset:
        for p in ("mlflow.db", "mlruns", "mlartifacts"):
            if os.path.isdir(p):
                shutil.rmtree(p)
            elif os.path.exists(p):
                os.remove(p)
        print("reset: removed mlflow.db / mlruns / mlartifacts")

    sha = sha256_of(find_original_train(params))
    print("data_sha256 of original train.csv:", sha)

    clean_path = resolve(args.data) if args.data else resolve(params["data"]["train_clean"])
    if not clean_path.exists():
        raise SystemExit(f"Cleaned training file not found: {clean_path}\n"
                         "It is produced by the data lead's cleaning code (Stage 1).")
    clean = pd.read_csv(clean_path)
    print("cleaned training rows:", len(clean), "from", clean_path)
    if not args.no_validate:
        problems = validate_clean(clean, params)
        if problems:
            raise SystemExit("The cleaned file does not look finished, so no model was trained:\n  - "
                             + "\n  - ".join(problems)
                             + "\nAsk the data lead for the final cleaned file (do not fix it here).")

    out = run_training(clean, params, sha)

    print("\n=== Runs (lower mae_cv is better) ===")
    for r in sorted(out["results"], key=lambda r: r["mae_cv"]):
        star = "  <- v1 / champion" if r["run_id"] == out["best"]["run_id"] else ""
        print(f"  {r['name']:24s} mae_cv={r['mae_cv']:.4f}  run_id={r['run_id']}{star}")

    tcfg = params["training"]
    findings_path = resolve_first(params["data"]["findings"])
    done = findings_path and fill_tracking(findings_path, tcfg, out["best"]["run_id"], out["version"])
    if done:
        print(f"\nwritten: {findings_path.relative_to(ROOT)} -> tracking ({done} lines)")
    else:
        print("\nfindings.yaml tracking block not found - paste these by hand:")
        print(f"  experiment_name: {tcfg['experiment_name']}\n  best_run_id: {out['best']['run_id']}\n"
              f"  registered_model_name: {tcfg['registered_model_name']}\n  champion_version: {out['version']}")
    print(f"registered: {tcfg['registered_model_name']} version {out['version']} @champion")
    print("saved:", tcfg["model_file"])
    print("\nNext: commit mlflow.db, models/model.joblib and the findings.yaml tracking lines.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
