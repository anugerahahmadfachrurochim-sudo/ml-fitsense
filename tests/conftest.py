import pytest


@pytest.fixture(autouse=True)
def _disable_real_discord_webhook(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests must never post to the webhook configured in a local .env file."""
    monkeypatch.delenv("DISCORD_WEBHOOK_URL", raising=False)
