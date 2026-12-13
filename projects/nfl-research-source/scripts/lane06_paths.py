"""Lane 06 path isolation — refuse sibling lanes, especially Lane 05 V1/V2."""

from __future__ import annotations

from pathlib import Path

LANE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = LANE_ROOT.parent

FORBIDDEN_LANE_DIRNAMES = (
    "lane-01-trading-bot",
    "lane-02-odds-desk",
    "lane-03-mlb-prediction-model",
    "lane-04-mlb-player-props",
    "lane-04-wnba-prediction-model",
    "lane-05-nfl-prediction-model",
)

# Lane 05 V1 / V2 write conventions. Refuse even if somehow mounted inside this lane.
FORBIDDEN_RELATIVE_PREFIXES = (
    Path("data/v2"),
    Path("outputs/v2"),
)


def _normalize_relative(path: Path, root: Path = LANE_ROOT) -> Path:
    resolved = path if path.is_absolute() else (root / path)
    resolved = resolved.resolve()
    root_resolved = root.resolve()
    try:
        return resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise ValueError(f"path escapes Lane 06 root: {path}") from exc


def _is_under(relative: Path, prefix: Path) -> bool:
    posix = relative.as_posix()
    head = prefix.as_posix()
    return posix == head or posix.startswith(head + "/")


def _contains_forbidden_lane(path: Path) -> str | None:
    parts = {part.lower() for part in path.resolve().parts}
    for name in FORBIDDEN_LANE_DIRNAMES:
        if name.lower() in parts:
            return name
    return None


def assert_lane06_write_allowed(path: Path, root: Path = LANE_ROOT) -> Path:
    """Return normalized relative path if this is an allowed Lane 06 write target."""
    forbidden_lane = _contains_forbidden_lane(path if path.is_absolute() else root / path)
    if forbidden_lane:
        raise ValueError(f"Lane 06 write forbidden for sibling lane path: {forbidden_lane}")

    relative = _normalize_relative(path, root)

    if any(_is_under(relative, prefix) for prefix in FORBIDDEN_RELATIVE_PREFIXES):
        raise ValueError(
            f"Lane 06 write forbidden for Lane 05 V1/V2 path convention: {relative.as_posix()}"
        )

    return relative


def assert_not_lane05_path(path: Path) -> None:
    resolved = path.resolve()
    if "lane-05-nfl-prediction-model" in {part.lower() for part in resolved.parts}:
        raise ValueError(f"Lane 05 path refused: {resolved}")
    posix = resolved.as_posix().lower()
    if "lane-05-nfl-prediction-model" in posix:
        raise ValueError(f"Lane 05 path refused: {resolved}")
