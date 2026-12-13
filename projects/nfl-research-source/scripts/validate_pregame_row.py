"""Fail-closed validation for Lane 06 pregame rows."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Mapping

from prop_families import PROGRAM_FAMILY_CODES  # noqa: E402

LANE_ID = "06"

PARTICIPATION_PREGAME = frozenset(
    {
        "UNKNOWN",
        "EXPECTED_ACTIVE",
        "INACTIVE",
        "DNP_DECLARED",
        "INJURY_SCRATCH",
        "MISSING_IDENTITY",
    }
)

SAME_GAME_LEAK_FIELDS = frozenset(
    {
        "official_outcome",
        "official_passing_yards",
        "passing_yards",
        "attempts",
        "completions",
        "offense_snaps",
        "snap_count",
        "snaps",
        "pbp_passing_yards",
    }
)

FEATURE_FORBIDDEN = SAME_GAME_LEAK_FIELDS | {
    "market_line",
    "market_price",
    "implied_probability",
    "sportsbook_line",
    "polymarket_price",
}


def _parse_utc(value: str, field: str) -> datetime:
    if not value or not isinstance(value, str):
        raise ValueError(f"{field} missing")
    text = value.replace("Z", "+00:00")
    parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        raise ValueError(f"{field} must be timezone-aware UTC")
    return parsed.astimezone(timezone.utc)


def assert_pregame_row_valid(row: Mapping[str, Any]) -> None:
    if row.get("lane_id") != LANE_ID:
        raise ValueError("lane_id must be '06'")
    family = row.get("prop_family")
    if family not in PROGRAM_FAMILY_CODES:
        raise ValueError(f"unknown prop_family: {family}")

    player_id = row.get("player_id")
    if not player_id or not str(player_id).strip():
        raise ValueError("missing identity: player_id (gsis_id) is required")

    status = row.get("participation_status_pregame")
    if status not in PARTICIPATION_PREGAME:
        raise ValueError(f"unknown participation_status_pregame: {status}")
    if status == "MISSING_IDENTITY":
        raise ValueError("missing identity: fail closed")
    if status != "UNKNOWN" and not row.get("participation_status_as_of_utc"):
        raise ValueError("participation_status_as_of_utc required when status is not UNKNOWN")

    kickoff = _parse_utc(str(row.get("kickoff_utc", "")), "kickoff_utc")
    as_of = _parse_utc(str(row.get("as_of_utc", "")), "as_of_utc")
    if as_of >= kickoff:
        raise ValueError("as_of_utc must be strictly before kickoff_utc")

    for field in SAME_GAME_LEAK_FIELDS:
        if field in row and row[field] is not None:
            raise ValueError(f"same-game postgame field forbidden on pregame row: {field}")

    features = row.get("training_features")
    if features is None:
        raise ValueError("training_features required")
    if not isinstance(features, Mapping):
        raise ValueError("training_features must be an object")
    leaked = sorted(set(features) & FEATURE_FORBIDDEN)
    if leaked:
        raise ValueError(f"forbidden training features: {leaked}")

    if row.get("market_line_is_feature") is True:
        raise ValueError("market_line must not be a training feature")
