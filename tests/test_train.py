"""Stage 2 tests. They use small synthetic data, so they never need the real CSVs."""
import copy
import hashlib

import joblib
import numpy as np
import pandas as pd
import pytest

from mp080.config import load_params
from mp080.train import (build_pipeline, feature_columns, fill_tracking, run_training, sha256_of,
                         validate_clean)


@pytest.fixture()
def params():
    return load_params()


@pytest.fixture()
def clean():
    """A small table shaped like the CLEANED training data (what the data lead hands over)."""
    rng = np.random.default_rng(0)
    n = 120
    df = pd.DataFrame({
        "storage_days": rng.integers(5, 181, n), "temp_set_c": rng.uniform(2, 10, n),
        "humidity_pct": rng.uniform(70, 95, n), "power_cuts_hours": rng.uniform(0.5, 6, n),
        "bag_weight_kg": rng.uniform(20, 60, n), "door_openings_per_day": rng.integers(2, 16, n),
        "crop": rng.choice(["apple", "onion", "potato"], n),
        "chamber": rng.choice(["Chamber 1", "Chamber 2", "Chamber 3"], n)})
    df["spoilage_pct"] = 2 + 0.03 * df.storage_days + 0.3 * df.temp_set_c + rng.normal(0, 0.2, n)
    return df


TEMPLATE = (
    "group_id: \"G170\"\r\n\r\ndata_issues:\r\n  leaking_column:\r\n    present: null\r\n\r\n"
    "tracking:\r\n  experiment_name: null\r\n  best_run_id: null        # the MLflow run id of your v1 model\r\n"
    "  registered_model_name: null\r\n  champion_version: null\r\n\r\n"
    "monitoring:\r\n  most_drifted_feature: null\r\n")


def test_sha256_matches_hashlib(tmp_path):
    f = tmp_path / "x.csv"
    f.write_bytes(b"a,b\n1,2\n")
    assert sha256_of(f) == hashlib.sha256(b"a,b\n1,2\n").hexdigest()


def test_pipeline_predicts_from_raw_columns(clean, params):
    numeric, categorical = feature_columns(params)
    X, y = clean[numeric + categorical], clean["spoilage_pct"]
    model = build_pipeline("LinearRegression", {}, numeric, categorical).fit(X, y)
    pred = model.predict(X.head(5))
    assert len(pred) == 5 and pred.min() > 0


def test_validate_clean_accepts_clean_and_rejects_dirty(clean, params):
    assert validate_clean(clean, params) == []
    dirty = clean.copy()
    dirty.loc[0, "spoilage_pct"] = 80                                   # a target typo left in
    dirty.loc[dirty.chamber == "Chamber 2", "power_cuts_hours"] *= 60   # a unit mix-up left in
    dirty.loc[1, "crop"] = "Appel"                                      # a 4th crop spelling
    msgs = " | ".join(validate_clean(dirty, params))
    assert "above 50" in msgs and "power_cuts_hours" in msgs and "'crop'" in msgs


def test_fill_tracking_changes_only_the_tracking_lines(tmp_path, params):
    f = tmp_path / "findings.yaml"
    f.write_bytes(TEMPLATE.encode())
    changed = fill_tracking(f, params["training"], "run123", 1)
    out = f.read_bytes().decode()
    assert changed == 4
    assert 'best_run_id: "run123"        # the MLflow run id of your v1 model\r\n' in out
    assert "champion_version: 1\r\n" in out
    assert out.split("tracking:")[0] == TEMPLATE.split("tracking:")[0]    # data part untouched
    assert out.endswith("monitoring:\r\n  most_drifted_feature: null\r\n")


def test_training_tracks_registers_and_sets_champion(clean, params, tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    from mlflow.tracking import MlflowClient
    monkeypatch.chdir(tmp_path)                       # mlruns/ is created here, not in the repo
    p = copy.deepcopy(params)
    p["training"]["cv_folds"] = 3
    p["training"]["model_file"] = str(tmp_path / "model.joblib")
    p["training"]["runs"] = [
        {"name": "lin", "model": "LinearRegression", "params": {}},
        {"name": "ridge", "model": "Ridge", "params": {"alpha": 1.0}},
        {"name": "rf", "model": "RandomForestRegressor", "params": {"n_estimators": 5}},
    ]
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    out = run_training(clean, p, "abc123", tracking_uri=uri)

    client = MlflowClient()
    exp = client.get_experiment_by_name(p["training"]["experiment_name"])
    runs = client.search_runs([exp.experiment_id])
    assert len(runs) == 3
    assert all(r.data.params["data_sha256"] == "abc123" for r in runs)
    assert all("mae_cv" in r.data.metrics for r in runs)

    name = p["training"]["registered_model_name"]
    champion = client.get_model_version_by_alias(name, "champion")
    assert int(champion.version) == 1 and champion.run_id == out["best"]["run_id"]
    numeric, categorical = feature_columns(p)
    saved = joblib.load(out["model_path"])
    assert saved.predict(clean.head(1)[numeric + categorical]).shape == (1,)

    with pytest.raises(SystemExit):                   # a second run must not silently make version 2
        run_training(clean, p, "abc123", tracking_uri=uri)
