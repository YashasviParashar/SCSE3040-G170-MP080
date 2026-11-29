"""Run from the repo root with src on PYTHONPATH and the course CSVs in data/."""
import shutil
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
from mlflow.tracking import MlflowClient
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error

from .clean import clean_training_data
from .config import load_params
from .train import feature_columns, sha256_of


def psi(reference, current):
    edges = np.percentile(reference, np.linspace(0, 100, 11))
    edges[0], edges[-1] = -np.inf, np.inf
    ref = np.clip(np.histogram(reference, edges)[0] / len(reference), 1e-6, None)
    cur = np.clip(np.histogram(current, edges)[0] / len(current), 1e-6, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def run():
    params = load_params()
    numeric, categorical = feature_columns(params)
    features = numeric + categorical
    target, group = params["columns"]["target"], params["columns"]["group"]
    raw = Path("data/train.csv")
    later = pd.read_csv("data/later.csv", parse_dates=["date"]).sort_values("date", kind="stable")
    holdout = pd.read_csv("data/holdout_features.csv")
    assert holdout.record_id.is_unique and holdout.record_id.notna().all()
    train = clean_training_data(raw, params["data"]["train_clean"])
    model_path = Path(params["training"]["model_file"])
    v1_path = model_path.with_name("v1.joblib")
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    client = MlflowClient()
    name = params["training"]["registered_model_name"]
    if not v1_path.exists():
        if int(client.get_model_version_by_alias(name, "champion").version) != 1:
            raise RuntimeError("The original v1 pipeline is required to replay Stage 4.")
        shutil.copyfile(model_path, v1_path)
    v1 = joblib.load(v1_path)
    drift = {column: psi(train[column], later[column]) for column in numeric}
    errors = {key: float(mean_absolute_error(rows[target], v1.predict(rows[features])))
              for key, rows in later.groupby(group)}
    split = int(len(later) * 0.7)
    fit = pd.concat([train, later.iloc[:split]], ignore_index=True)
    check = later.iloc[split:]
    v2 = clone(v1).fit(fit[features], fit[target])
    mae1, mae2 = [float(mean_absolute_error(check[target], model.predict(check[features])))
                  for model in (v1, v2)]
    promote = mae2 <= 0.95 * mae1
    sha = sha256_of(raw)
    input_hash = sha256_of(Path("data/later.csv"))
    versions = {str(v.version): v for v in client.search_model_versions(f"name = '{name}'")}
    if set(versions) == {"1"}:
        mlflow.set_experiment(params["training"]["experiment_name"])
        with mlflow.start_run(run_name="v2_chronological_retrain") as run_info:
            mlflow.log_params({"data_sha256": sha, "later_sha256": input_hash,
                               "train_rows": len(fit), "check_rows": len(check)})
            mlflow.log_metrics({"mae_v1_on_check": mae1, "mae_v2_on_check": mae2})
            # Keep the registry source portable when the repository moves machines.
            folder = Path("models/v2")
            mlflow.sklearn.save_model(v2, str(folder), serialization_format="cloudpickle",
                                      pip_requirements=Path("requirements.txt").read_text().splitlines())
            client.create_model_version(name, folder.as_posix(), run_id=run_info.info.run_id)
    elif set(versions) == {"1", "2"}:
        recorded = client.get_run(versions["2"].run_id).data
        if (recorded.params.get("data_sha256") != sha or
                recorded.params.get("later_sha256") != input_hash or
                not np.isclose(recorded.metrics["mae_v2_on_check"], mae2)):
            raise RuntimeError("Registered v2 differs from this retrain.")
    else:
        raise RuntimeError("Unexpected registry history.")
    version = 2 if promote else 1
    selected = mlflow.sklearn.load_model("models/v2") if promote else v1
    client.set_registered_model_alias(name, "champion", str(version))
    if promote:
        joblib.dump(selected, model_path)
    else:
        shutil.copyfile(v1_path, model_path)
    out = Path("predictions/holdout_predictions.csv")
    out.parent.mkdir(exist_ok=True)
    holdout.assign(prediction=selected.predict(holdout[features]))[
        ["record_id", "prediction"]].to_csv(out, index=False)
    findings_path = Path("findings.yaml")
    findings = yaml.safe_load(findings_path.read_text())
    findings["tracking"]["champion_version"] = version
    findings["monitoring"] = {
        "psi": drift, "most_drifted_feature": max(drift, key=drift.get),
        "mae_by_group": errors, "worst_served_group": max(errors, key=errors.get),
        "mae_v1_on_check": mae1, "mae_v2_on_check": mae2,
        "decision": "promote" if promote else "keep",
    }
    findings_path.write_text(yaml.safe_dump(findings, sort_keys=False), encoding="utf-8")
    Path("reports").mkdir(exist_ok=True)
    shutil.copyfile(findings_path, "reports/findings.yaml")


if __name__ == "__main__":
    run()
