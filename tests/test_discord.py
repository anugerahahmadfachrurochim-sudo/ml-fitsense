import json

import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.notifications import discord


class _FakeResponse:
    def __init__(self, status: int = 204) -> None:
        self.status = status

    def getcode(self) -> int:
        return self.status

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *_: object) -> bool:
        return False


def test_build_payload_contains_bilingual_safe_embed() -> None:
    payload = discord.build_discord_payload(
        "Judul / Title",
        "Isi pesan / Message body",
        color=discord.COLOR_SUCCESS,
        fields=[{"name": "Service", "value": "fitsense-ml", "inline": True}],
        username="FitSense ML Test",
    )

    assert payload["username"] == "FitSense ML Test"
    assert payload["allowed_mentions"] == {"parse": []}
    embed = payload["embeds"][0]
    assert embed["title"] == "Judul / Title"
    assert embed["description"] == "Isi pesan / Message body"
    assert embed["color"] == discord.COLOR_SUCCESS
    assert embed["footer"]["text"] == discord.FOOTER_TEXT
    assert embed["fields"] == [
        {"name": "Service", "value": "fitsense-ml", "inline": True}
    ]
    assert embed["timestamp"]


def test_send_discord_skips_without_webhook(monkeypatch: pytest.MonkeyPatch) -> None:
    called = False

    def fake_urlopen(*_args: object, **_kwargs: object) -> _FakeResponse:
        nonlocal called
        called = True
        return _FakeResponse()

    monkeypatch.setattr(discord.urllib.request, "urlopen", fake_urlopen)

    assert discord.send_discord("Skip", "No webhook configured") is False
    assert called is False


def test_send_discord_posts_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def fake_urlopen(request: object, timeout: float | None = None) -> _FakeResponse:
        captured["request"] = request
        captured["timeout"] = timeout
        return _FakeResponse(204)

    monkeypatch.setenv("DISCORD_WEBHOOK_URL", "https://discord.example/api/webhooks/1/token")
    monkeypatch.setenv("DISCORD_TIMEOUT_SECONDS", "2.5")
    monkeypatch.setattr(discord.urllib.request, "urlopen", fake_urlopen)

    sent = discord.notify_startup(port=8082, version="1.0.0")

    assert sent is True
    request = captured["request"]
    assert request.full_url == "https://discord.example/api/webhooks/1/token"
    assert request.get_method() == "POST"
    assert request.get_header("Content-type") == "application/json"
    body = json.loads(request.data.decode("utf-8"))
    assert body["embeds"][0]["title"] == "ML FitSense aktif / online"
    assert "port 8082" in body["embeds"][0]["description"]
    assert captured["timeout"] == 2.5


def test_send_discord_swallows_network_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_urlopen(*_args: object, **_kwargs: object) -> _FakeResponse:
        raise OSError("network down")

    monkeypatch.setenv("DISCORD_WEBHOOK_URL", "https://discord.example/api/webhooks/1/token")
    monkeypatch.setattr(discord.urllib.request, "urlopen", fake_urlopen)

    assert discord.send_discord("Gagal", "Tes kegagalan") is False


def test_app_startup_sends_discord_notification(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[dict[str, object]] = []

    def fake_urlopen(request: object, timeout: float | None = None) -> _FakeResponse:
        captured.append(json.loads(request.data.decode("utf-8")))
        return _FakeResponse(204)

    monkeypatch.setenv("DISCORD_WEBHOOK_URL", "https://discord.example/api/webhooks/1/token")
    monkeypatch.setattr(discord.urllib.request, "urlopen", fake_urlopen)

    with TestClient(create_app()) as client:
        assert client.get("/health").status_code == 200

    assert len(captured) == 1
    embed = captured[0]["embeds"][0]
    assert embed["title"] == "ML FitSense aktif / online"
    assert "8082" in embed["description"]


def test_predict_model_rejection_alerts_discord(monkeypatch: pytest.MonkeyPatch) -> None:
    import src.api.routes.predict as predict_route

    alerts: list[list[str]] = []
    monkeypatch.setattr(
        predict_route,
        "load_default_predictor",
        lambda: (_ for _ in ()).throw(
            predict_route.IncompatibleModelError(("bad schema",))
        ),
    )
    monkeypatch.setattr(
        predict_route,
        "notify_model_rejected",
        lambda reasons: alerts.append(list(reasons)) or True,
    )

    client = TestClient(create_app())
    response = client.post("/predict", json={"activity_kind": "running"})

    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "model_registry_rejected"
    assert alerts == [["bad schema"]]
