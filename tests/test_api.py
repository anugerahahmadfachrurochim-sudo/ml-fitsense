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
