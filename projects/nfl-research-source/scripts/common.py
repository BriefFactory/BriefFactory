"""Shared capture/build helpers for Lane 06. Isolated from Lane 05."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

EASTERN = ZoneInfo("America/New_York")
UTC = timezone.utc

ODDS_COLUMN_MARKERS = (
    "spread",
    "total_line",
    "away_moneyline",
    "home_moneyline",
    "away_spread_odds",
    "home_spread_odds",
    "under_odds",
    "over_odds",
)


def utc_now() -> datetime:
    return datetime.now(UTC).replace(microsecond=0)


def utc_stamp(moment: datetime | None = None) -> str:
    value = moment or utc_now()
    return value.strftime("%Y%m%dT%H%M%SZ")


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        handle.write(payload)
        temporary = Path(handle.name)
    os.replace(temporary, path)


def atomic_write_text(path: Path, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


def write_json(path: Path, payload: object) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")


def parse_kickoff_utc(gameday: object, gametime: object) -> datetime:
    if gameday is None or gametime is None:
        raise ValueError("missing gameday or gametime")
    day = str(gameday).strip()
    time = str(gametime).strip()
    if not day or not time or day.lower() == "nan" or time.lower() == "nan":
        raise ValueError("missing gameday or gametime")
    local = datetime.strptime(f"{day} {time}", "%Y-%m-%d %H:%M")
    return local.replace(tzinfo=EASTERN).astimezone(UTC)


def looks_like_odds_column(name: str) -> bool:
    lowered = name.lower()
    return any(marker in lowered for marker in ODDS_COLUMN_MARKERS)
