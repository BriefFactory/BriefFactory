"""Lane 06 prop-family catalog. First forecast family stays passing yards (QB)."""

from __future__ import annotations

from dataclasses import dataclass

SKILL = frozenset({"QB", "RB", "WR", "TE", "FB", "HB"})
PASS_CATCHERS = frozenset({"WR", "TE", "RB", "FB", "HB"})
RUSHERS = frozenset({"RB", "QB", "WR", "TE", "FB", "HB"})
KICKERS = frozenset({"K"})
QB = frozenset({"QB"})


@dataclass(frozen=True)
class FamilySpec:
    code: str
    plain_name: str
    nflverse_column: str | None
    positions: frozenset[str] | None
    kind: str  # count | binary
    derived: str | None = None
    wave: int = 1


# Wave 1: box-score countable labels from the existing nflverse weekly stats capture.
# These are research labels, not bets.
# Wave 2: market taxonomy stubs that need PBP (first TD / longest) before outcomes.
PROGRAM_FAMILIES: dict[str, FamilySpec] = {
    "passing_yards": FamilySpec("passing_yards", "passing yards", "passing_yards", QB, "count", wave=1),
    "passing_tds": FamilySpec("passing_tds", "passing touchdowns", "passing_tds", QB, "count", wave=1),
    "completions": FamilySpec("completions", "completions", "completions", QB, "count", wave=1),
    "attempts": FamilySpec("attempts", "pass attempts", "attempts", QB, "count", wave=1),
    "rushing_yards": FamilySpec("rushing_yards", "rushing yards", "rushing_yards", RUSHERS, "count", wave=1),
    "rushing_tds": FamilySpec("rushing_tds", "rushing touchdowns", "rushing_tds", RUSHERS, "count", wave=1),
    "receiving_yards": FamilySpec("receiving_yards", "receiving yards", "receiving_yards", PASS_CATCHERS, "count", wave=1),
    "receptions": FamilySpec("receptions", "receptions", "receptions", PASS_CATCHERS, "count", wave=1),
    "receiving_tds": FamilySpec("receiving_tds", "receiving touchdowns", "receiving_tds", PASS_CATCHERS, "count", wave=1),
    "field_goals": FamilySpec("field_goals", "field goals made", "fg_made", KICKERS, "count", wave=1),
    "fantasy_points_ppr": FamilySpec(
        "fantasy_points_ppr",
        "fantasy points (PPR)",
        "fantasy_points_ppr",
        SKILL,
        "count",
        wave=1,
    ),
    "rushing_attempts": FamilySpec(
        "rushing_attempts",
        "rushing attempts",
        "carries",
        RUSHERS,
        "count",
        wave=1,
    ),
    "scrimmage_yards": FamilySpec(
        "scrimmage_yards",
        "scrimmage yards",
        None,
        SKILL,
        "count",
        derived="rush_plus_rec_yards",
        wave=1,
    ),
    "interceptions": FamilySpec(
        "interceptions",
        "interceptions thrown",
        "passing_interceptions",
        QB,
        "count",
        wave=1,
    ),
    "anytime_td": FamilySpec(
        "anytime_td",
        "anytime touchdown (rush + receiving + special teams)",
        None,
        None,
        "binary",
        derived="rush_rec_st_td",
        wave=1,
    ),
    # Wave 2 stubs — Polymarket US taxonomy only until PBP outcomes exist.
    "first_td": FamilySpec(
        "first_td",
        "first touchdown scorer",
        None,
        SKILL,
        "binary",
        derived="pbp_first_td",
        wave=2,
    ),
    "team_first_td": FamilySpec(
        "team_first_td",
        "team first touchdown",
        None,
        SKILL,
        "binary",
        derived="pbp_team_first_td",
        wave=2,
    ),
    "longest_reception": FamilySpec(
        "longest_reception",
        "longest reception",
        None,
        PASS_CATCHERS,
        "count",
        derived="pbp_longest_reception",
        wave=2,
    ),
    "longest_rush": FamilySpec(
        "longest_rush",
        "longest rush",
        None,
        RUSHERS,
        "count",
        derived="pbp_longest_rush",
        wave=2,
    ),
    "most_receiving_yards": FamilySpec(
        "most_receiving_yards",
        "most receiving yards (game)",
        None,
        PASS_CATCHERS,
        "binary",
        derived="relative_most_rec_yards",
        wave=2,
    ),
    "most_rushing_yards": FamilySpec(
        "most_rushing_yards",
        "most rushing yards (game)",
        None,
        RUSHERS,
        "binary",
        derived="relative_most_rush_yards",
        wave=2,
    ),
    "most_passing_yards": FamilySpec(
        "most_passing_yards",
        "most passing yards (game)",
        None,
        QB,
        "binary",
        derived="relative_most_pass_yards",
        wave=2,
    ),
}

FIRST_FORECAST_FAMILY = "passing_yards"
PROGRAM_FAMILY_CODES = frozenset(PROGRAM_FAMILIES)


def family_codes() -> tuple[str, ...]:
    return tuple(PROGRAM_FAMILIES)
