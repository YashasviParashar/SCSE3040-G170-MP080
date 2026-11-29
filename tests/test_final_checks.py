"""Final end-to-end checks across all four stages (tester: S24CSEU0275).

These run after Stages 1-4 were finished and check that the pieces agree with
each other and with PROBLEM.md / STUDENT_HANDBOOK.md. They only use files that
are committed to git, so they also pass in GitHub Actions, where the DVC data
is not present. Checks that need the CSVs are skipped when the data is missing.
"""
from pathlib import Path

import joblib
import pandas as pd
import pytest
import yaml
from fastapi.testclient import TestClient

from app.main import app

ROOT = Path(__file__).resolve().parents[1]
NUMERIC = ["storage_days", "temp_set_c", "humidity_pct", "power_cuts_hours",
           "bag_weight_kg", "door_openings_per_day"]
VALID_LOT = {"storage_days": 120, "temp_set_c": 4.0, "humidity_pct": 90.0,
             "power_cuts_hours": 5.0, "bag_weight_kg": 50.0,
             "door_openings_per_day": 6.0, "crop": "potato", "chamber": "Chamber 2"}


def load_yaml(rel):
    return yaml.safe_load((ROOT / rel).read_text())


@pytest.fixture(scope="module")
def findings():
    return load_yaml("reports/findings.yaml")


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


# ---------- Stage 1: repo, DVC, data problems ----------

def test_stage1_dvc_tracks_data_not_git():
    for name in ["train.csv", "later.csv", "holdout_features.csv"]:
        dvc_file = ROOT / "data" / f"{name}.dvc"
        assert dvc_file.exists(), f"{dvc_file.name} missing"
        out = yaml.safe_load(dvc_file.read_text())["outs"][0]
        assert out["path"] == name and len(out["md5"]) == 32
    ignored = (ROOT / "data" / ".gitignore").read_text()
    assert "/train.csv" in ignored


def test_stage1_findings_cover_all_seven_problems(findings):
    seven = {"leaking_column", "unit_mixup", "sentinel_value", "duplicate_rows",
             "stuck_sensor", "target_typos", "spelling_variants"}
    assert set(findings["data_issues"]) == seven
    for name, issue in findings["data_issues"].items():
        assert isinstance(issue["present"], bool), name
    assert findings["group_id"] == "G170" and findings["problem_id"] == "MP080"


def test_stage1_root_and_reports_findings_agree():
    assert load_yaml("findings.yaml") == load_yaml("reports/findings.yaml")


# ---------- Stage 2: training, MLflow, served model ----------

def test_stage2_leaking_column_is_not_a_model_input(findings):
    leak = findings["data_issues"]["leaking_column"]["column"]
    model = joblib.load(ROOT / "models" / "model.joblib")
    used = list(model.feature_names_in_)
    assert sorted(used) == sorted(NUMERIC + ["crop", "chamber"])
    assert leak not in used


def test_stage2_served_model_is_the_champion():
    mlflow = pytest.importorskip("mlflow")
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    champion = mlflow.sklearn.load_model("models:/mp080-spoilage-model@champion")
    served = joblib.load(ROOT / "models" / "model.joblib")
    row = pd.DataFrame([VALID_LOT])
    assert served.predict(row)[0] == pytest.approx(champion.predict(row)[0])


# ---------- Stage 3: API rules, Docker, Kubernetes ----------

@pytest.mark.parametrize("field, ok, bad", [("storage_days", 350, 351),
                                            ("bag_weight_kg", 20, 19.9)])
def test_stage3_client_rules_exact_boundaries(client, field, ok, bad):
    assert client.post("/predict", json={**VALID_LOT, field: ok}).status_code == 200
    assert client.post("/predict", json={**VALID_LOT, field: bad}).status_code == 422


def test_stage3_leaking_column_rejected_by_api(client, findings):
    leak = findings["data_issues"]["leaking_column"]["column"]
    assert client.post("/predict", json={**VALID_LOT, leak: 9.0}).status_code == 422


def test_stage3_dockerfile_serves_on_8000():
    text = (ROOT / "Dockerfile").read_text()
    assert "models/model.joblib" in text and "8000" in text
    assert "data" not in (ROOT / ".dockerignore").read_text().replace("**", "")


def test_stage3_kubernetes_matches_problem_spec():
    dep = load_yaml("k8s/deployment.yaml")
    svc = load_yaml("k8s/service.yaml")
    assert dep["metadata"]["name"] == "mp080-api"
    assert svc["metadata"]["name"] == "mp080-svc"
    assert dep["spec"]["replicas"] == 3
    labels = dep["spec"]["template"]["metadata"]["labels"]
    assert dep["spec"]["selector"]["matchLabels"].items() <= labels.items()
    assert svc["spec"]["selector"].items() <= labels.items()
    box = dep["spec"]["template"]["spec"]["containers"][0]
    assert box["image"] == "mp080-api:1.0"
    assert box["ports"][0]["containerPort"] == 8000
    assert svc["spec"]["ports"][0] == {"port": 80, "targetPort": 8000}
    ready, live = box["readinessProbe"], box["livenessProbe"]
    assert ready["httpGet"]["path"] == live["httpGet"]["path"] == "/health"
    assert live["initialDelaySeconds"] > ready["initialDelaySeconds"]


# ---------- Stage 4: monitoring, promotion, holdout ----------

def test_stage4_answers_follow_from_the_numbers(findings):
    mon = findings["monitoring"]
    assert set(mon["psi"]) == set(NUMERIC)
    assert mon["most_drifted_feature"] == max(mon["psi"], key=mon["psi"].get)
    assert mon["worst_served_group"] == max(mon["mae_by_group"], key=mon["mae_by_group"].get)
    rule_says_promote = mon["mae_v2_on_check"] <= 0.95 * mon["mae_v1_on_check"]
    assert mon["decision"] == ("promote" if rule_says_promote else "keep")
    if mon["decision"] == "promote":
        assert findings["tracking"]["champion_version"] == 2


def test_stage4_holdout_predictions_file_shape():
    preds = pd.read_csv(ROOT / "predictions" / "holdout_predictions.csv")
    assert list(preds.columns) == ["record_id", "prediction"]
    assert len(preds) == 250 and preds["record_id"].is_unique
    assert preds["prediction"].notna().all()
    assert preds["prediction"].between(0, 100).all()


@pytest.mark.skipif(not (ROOT / "data" / "holdout_features.csv").exists(),
                    reason="DVC data not pulled")
def test_stage4_predictions_cover_every_holdout_record():
    holdout = pd.read_csv(ROOT / "data" / "holdout_features.csv")
    preds = pd.read_csv(ROOT / "predictions" / "holdout_predictions.csv")
    assert set(preds["record_id"]) == set(holdout["record_id"])
