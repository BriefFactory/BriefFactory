"""Load Polymarket US API credentials from env / gitignored .env (never log values)."""

from __future__ import annotations

import os
from pathlib import Path

LANE_ROOT = Path(__file__).resolve().parents[1]
KEY_ID_NAMES = ("POLYMARKET_KEY_ID", "POLYMARKET_US_KEY_ID")
SECRET_NAMES = ("POLYMARKET_SECRET_KEY", "POLYMARKET_US_SECRET_KEY", "POLYMARKET_US_SECRET")


def _parse_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    # utf-8-sig strips BOM if a Windows editor added one
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, _, value = line.partition("=")
        name = name.strip()
        value = value.strip().strip('"').strip("'")
        if name:
            values[name] = value
    return values


def load_polymarket_us_creds(*, required: bool = True) -> tuple[str, str] | None:
    """Return (key_id, secret_key).

    If required=False and missing, return None (ops --allow-skip).
    Never print credential values.
    """
    merged: dict[str, str] = {}
    merged.update(_parse_env_file(LANE_ROOT / ".env"))
    for name in (*KEY_ID_NAMES, *SECRET_NAMES):
        env_val = os.environ.get(name, "").strip()
        if env_val:
            merged[name] = env_val

    key_id = ""
    secret = ""
    for name in KEY_ID_NAMES:
        key_id = merged.get(name, "").strip()
        if key_id:
            break
    for name in SECRET_NAMES:
        secret = merged.get(name, "").strip()
        if secret:
            break
    if not key_id or not secret:
        if required:
            raise RuntimeError(
                "Polymarket US credentials not found. Save POLYMARKET_KEY_ID and "
                "POLYMARKET_SECRET_KEY to lane-06 .env (gitignored), or set them in the "
                "environment. Create keys at https://polymarket.us/developer"
            )
        return None
    return key_id, secret
