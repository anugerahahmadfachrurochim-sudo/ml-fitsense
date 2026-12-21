from fastapi import Header, HTTPException

from ..config import API_KEY


def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    """Enforce the shared key only when the deployment configures one."""
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="invalid_api_key")
