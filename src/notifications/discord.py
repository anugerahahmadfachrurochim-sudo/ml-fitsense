"""Discord webhook notifications for the FitSense ML service.

The webhook URL is a secret and is read from ``DISCORD_WEBHOOK_URL`` (loaded
from a local, git-ignored ``.env`` file or the process environment). Delivery
failures are logged and swallowed so monitoring never breaks inference.
"""

from __future__ import annotations

import json
import logging
import os
import urllib.request
from datetime import datetime, timezone
from typing import Any, Sequence

from .. import config as _config  # noqa: F401 - loads the local .env file

logger = logging.getLogger(__name__)

COLOR_INFO = 0x5865F2
COLOR_SUCCESS = 0x2ECC71
COLOR_WARNING = 0xF1C40F
COLOR_ERROR = 0xE74C3C

DEFAULT_USERNAME = "FitSense ML"
FOOTER_TEXT = "FitSense ML • FastAPI"
DEFAULT_TIMEOUT_SECONDS = 5.0


def _clip(value: Any, limit: int) -> str:
    text = str(value)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def webhook_url() -> str:
    """Return the configured Discord webhook URL, or an empty string."""
    return os.getenv("DISCORD_WEBHOOK_URL", "").strip()


def _username() -> str:
    return os.getenv("DISCORD_USERNAME", "").strip() or DEFAULT_USERNAME


def _timeout() -> float:
    raw = os.getenv("DISCORD_TIMEOUT_SECONDS", "").strip()
    if not raw:
        return DEFAULT_TIMEOUT_SECONDS
    try:
        value = float(raw)
    except ValueError:
        return DEFAULT_TIMEOUT_SECONDS
    return value if value > 0 else DEFAULT_TIMEOUT_SECONDS


def build_discord_payload(
    title: str,
    description: str,
    *,
    color: int = COLOR_INFO,
    fields: Sequence[dict[str, Any]] | None = None,
    username: str | None = None,
) -> dict[str, Any]:
    """Build a safe Discord webhook payload with one embed."""
    embed_fields = []
    for field in fields or ():
        embed_fields.append(
            {
                "name": _clip(field.get("name", ""), 256),
                "value": _clip(field.get("value", ""), 1024),
                "inline": bool(field.get("inline", True)),
            }
        )
    embed: dict[str, Any] = {
        "title": _clip(title, 256),
        "description": _clip(description, 4096),
        "color": color,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "footer": {"text": FOOTER_TEXT},
    }
    if embed_fields:
        embed["fields"] = embed_fields
    return {
        "username": username or _username(),
        "allowed_mentions": {"parse": []},
        "embeds": [embed],
    }


def send_discord(
    title: str,
    description: str,
    *,
    color: int = COLOR_INFO,
    fields: Sequence[dict[str, Any]] | None = None,
) -> bool:
    """Post an embed to the configured Discord webhook. Never raises."""
    url = webhook_url()
    if not url:
        logger.info("Discord webhook not configured; skipping: %s", title)
        return False
    try:
        payload = build_discord_payload(title, description, color=color, fields=fields)
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "User-Agent": "FitSenseML/1.0",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=_timeout()) as response:
            status = getattr(response, "status", response.getcode())
        if 200 <= int(status) < 300:
            logger.info("Discord notification sent: %s", title)
            return True
        logger.warning("Discord webhook returned HTTP %s", status)
        return False
    except Exception as error:  # noqa: BLE001 - monitoring must never fail requests
        logger.warning("Discord webhook delivery failed: %s", error)
        return False


def notify_startup(*, port: int = 8082, version: str = "1.0.0") -> bool:
    """Announce that the ML service started."""
    return send_discord(
        "ML FitSense aktif / online",
        (
            f"Layanan ML FitSense berjalan di port {port} (versi {version}).\n"
            f"FitSense ML service is running on port {port} (version {version})."
        ),
        color=COLOR_SUCCESS,
        fields=[
            {"name": "Service", "value": "fitsense-ml", "inline": True},
            {"name": "Port", "value": str(port), "inline": True},
        ],
    )


def notify_model_rejected(reasons: Sequence[str]) -> bool:
    """Report a rejected model registry on /predict."""
    detail = ", ".join(str(reason) for reason in reasons) or "unknown"
    return send_discord(
        "Registry model ditolak / Model registry rejected",
        (
            "Permintaan /predict gagal karena artefak model tidak kompatibel.\n"
            "The /predict request failed because the model artifacts are incompatible."
        ),
        color=COLOR_ERROR,
        fields=[{"name": "Alasan / Reasons", "value": detail, "inline": False}],
    )
