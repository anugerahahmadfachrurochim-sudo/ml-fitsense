from fastapi.testclient import TestClient

from src.api.app import create_app

client = TestClient(create_app())


def test_health_endpoint() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "service": "fitsense-ml",
        "version": "1.0.0",
    }


def test_models_endpoint_reports_the_registry() -> None:
    response = client.get("/models")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ready"
    assert body["modelVersion"] == "fitsense-ml-v3"
    assert body["modules"]
    assert set(body["locales"]) == {"id", "en"}


def test_api_key_is_enforced_only_when_configured(monkeypatch) -> None:
    import src.api.dependencies as dependencies

    monkeypatch.setattr(dependencies, "API_KEY", "secret")

    denied = client.post("/analyze", json={"height_cm": 170})
    assert denied.status_code == 401

    allowed = client.post(
        "/analyze", json={"height_cm": 170}, headers={"x-api-key": "secret"}
    )
    assert allowed.status_code == 200


def test_analyze_returns_the_bilingual_envelope() -> None:
    response = client.post(
        "/analyze?locale=en",
        json={
            "height_cm": 175,
            "body_weight_kg": 70,
            "heart_rate": 78,
            "systolic_bp": 120,
            "diastolic_bp": 80,
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["locale"] == "en"
    assert body["status"] in {"ok", "insufficient_data"}
    assert body["result"]["health"]["bmiCategoryLabel"]
    assert "result" in body


def test_analyze_includes_the_trained_models() -> None:
    response = client.post(
        "/analyze?locale=id",
        json={
            "activity_kind": "running",
            "duration_minutes": 30,
            "distance_km": 4.5,
            "average_heart_rate": 150,
            "height_cm": 170,
            "body_weight_kg": 65,
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["models"]["modelVersion"]
    assert body["models"]["predictions"]["calories"]["status"] == "ok"
    assert body["models"]["recommendations"] is not None


def test_predict_endpoint_serves_the_registry() -> None:
    response = client.post(
        "/predict?locale=id",
        json={
            "activity_kind": "running",
            "duration_minutes": 30,
            "distance_km": 4.5,
            "average_heart_rate": 150,
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["locale"] == "id"
    assert body["predictions"]["intensity"]["status"] == "ok"
    assert set(body["disclaimers"]) == {"id", "en"}


def test_predict_gives_gym_its_own_recommendation() -> None:
    response = client.post(
        "/predict?locale=id", json={"activity_kind": "gym", "duration_minutes": 30}
    )

    keys = [item["key"] for item in response.json()["recommendations"]]
    assert "rec_gym_recovery" in keys


def test_predict_gives_fitness_its_own_recommendation() -> None:
    response = client.post(
        "/predict?locale=en", json={"activity_kind": "fitness", "duration_minutes": 30}
    )

    keys = [item["key"] for item in response.json()["recommendations"]]
    assert "rec_fitness_mix" in keys


def test_analyze_abstains_on_an_empty_observation() -> None:
    response = client.post("/analyze", json={})

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "insufficient_data"
    assert body["confidence"] == 0
    assert body["result"] == {}


def test_analyze_rejects_an_unknown_locale() -> None:
    response = client.post("/analyze?locale=fr", json={"height_cm": 175})

    assert response.status_code == 422


def test_motion_predict_returns_backend_fallback_with_model_metadata() -> None:
    response = client.post(
        "/motion/predict",
        json={
            "window_id": "window-1",
            "samples": [
                {
                    "accelerometer_x": 0.8,
                    "accelerometer_y": 0.1,
                    "accelerometer_z": 9.8,
                    "gyroscope_x": 0.1,
                    "gyroscope_y": 0.1,
                    "gyroscope_z": 0.1,
                }
            ],
        },
    )

    assert response.status_code == 200
    assert response.json()["source"] == "backend_fallback"
    assert response.json()["activity"] == "walking"
