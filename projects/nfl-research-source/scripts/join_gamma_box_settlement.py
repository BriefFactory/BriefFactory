"""Paper-join Gamma player-prop markets to nflverse box labels. Not a bet."""



from __future__ import annotations

if __name__ == '__main__':
    raise SystemExit('Operational entrypoint is disabled in this public export. Run python demo.py for the offline synthetic example.')


import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

from common import utc_now, write_json  # noqa: E402
from lane06_paths import LANE_ROOT, assert_lane06_write_allowed, assert_not_lane05_path  # noqa: E402

KICKOFF_WINDOW_SECONDS = 4 * 3600
OR_MORE = re.compile(r"\bor more\b", re.I)


def parse_utc(value: object) -> datetime | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return None
    text = text.replace(" ", "T")
    if text.endswith("+00"):
        text = text + ":00"
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def market_style(question: object, prop_family: object) -> str:
    if str(prop_family) == "anytime_td":
        return "yes_if_ge_1"
    if OR_MORE.search(str(question or "")):
        return "yes_if_ge_line"
    return "over_if_gt_line"


def box_side(outcome: float, line: float | None, style: str) -> str | None:
    if style == "yes_if_ge_1":
        return "Yes" if outcome >= 1 else "No"
    if line is None or pd.isna(line):
        return None
    if style == "yes_if_ge_line":
        return "Yes" if outcome >= float(line) else "No"
    if outcome == float(line):
        return "PUSH"
    return "Over" if outcome > float(line) else "Under"


def sides_match(gamma: str, box: str) -> bool:
    aliases = {
        "Yes": {"Yes", "Over"},
        "No": {"No", "Under"},
        "Over": {"Over", "Yes"},
        "Under": {"Under", "No"},
        "PUSH": {"PUSH"},
    }
    return gamma in aliases.get(box, {box})


def match_game(player_games: pd.DataFrame, kickoff: datetime | None) -> dict[str, object]:
    if player_games.empty:
        return {"status": "NO_BOX_FOR_PLAYER"}
    if kickoff is None:
        if len(player_games) == 1:
            row = player_games.iloc[0]
            return {
                "status": "JOINED_UNIQUE_GAME",
                "game_id": row["game_id"],
                "kickoff_utc": row["kickoff_utc"],
                "official_outcome": row["official_outcome"],
                "season_type": row["season_type"],
            }
        return {"status": "MISSING_KICKOFF"}
    kickoff_ts = kickoff.timestamp()
    deltas = []
    for _, row in player_games.iterrows():
        box_kick = parse_utc(row["kickoff_utc"])
        if box_kick is None:
            continue
        deltas.append((abs(box_kick.timestamp() - kickoff_ts), row))
    if not deltas:
        return {"status": "NO_BOX_KICKOFF"}
    deltas.sort(key=lambda item: item[0])
    best = deltas[0]
    if best[0] > KICKOFF_WINDOW_SECONDS:
        return {"status": "KICKOFF_MISMATCH", "delta_seconds": int(best[0])}
    if len(deltas) > 1 and deltas[1][0] <= KICKOFF_WINDOW_SECONDS:
        return {"status": "AMBIGUOUS_GAME"}
    row = best[1]
    return {
        "status": "JOINED",
        "game_id": row["game_id"],
        "kickoff_utc": row["kickoff_utc"],
        "official_outcome": row["official_outcome"],
        "season_type": row["season_type"],
        "delta_seconds": int(best[0]),
    }


def join_tables(markets: pd.DataFrame, outcomes: pd.DataFrame) -> pd.DataFrame:
    work = markets.copy()
    if "market_scope" in work.columns:
        work = work.loc[work["market_scope"].astype("string").str.upper() == "GAME"].copy()
    if "identity_status" in work.columns:
        work = work.loc[work["identity_status"].astype("string") == "JOINED"].copy()
    grouped: dict[tuple[str, str], pd.DataFrame] = {}
    if not outcomes.empty:
        for (family, player_id), grp in outcomes.groupby(["prop_family", "player_id"], sort=False):
            grouped[(str(family), str(player_id))] = grp
    rows: list[dict] = []
    for _, market in work.iterrows():
        family = str(market.get("prop_family") or "")
        player_id = str(market.get("player_id") or "")
        style = market_style(market.get("question"), family)
        family_games = grouped.get((family, player_id), pd.DataFrame())
        hit = match_game(family_games, parse_utc(market.get("kickoff_utc")))
        gamma_side = market.get("settled_side")
        if gamma_side is not None and (isinstance(gamma_side, float) and pd.isna(gamma_side)):
            gamma_side = None
        box_result = None
        official = hit.get("official_outcome")
        line = market.get("market_line")
        line_value = None if line is None or (isinstance(line, float) and pd.isna(line)) else float(line)
        if official is not None and not (isinstance(official, float) and pd.isna(official)):
            box_result = box_side(float(official), line_value, style)
        gamma_str = None if gamma_side is None else str(gamma_side)
        match_ok = (
            gamma_str is not None
            and box_result is not None
            and box_result != "PUSH"
            and sides_match(gamma_str, box_result)
        )
        rows.append(
            {
                "question": market.get("question"),
                "prop_family": family,
                "player_id": player_id,
                "display_name_raw": market.get("display_name_raw"),
                "market_line": line_value,
                "market_style": style,
                "market_kickoff_utc": market.get("kickoff_utc"),
                "gamma_settled_side": gamma_str,
                "join_status": hit["status"],
                "game_id": hit.get("game_id"),
                "box_kickoff_utc": hit.get("kickoff_utc"),
                "official_outcome": None if official is None or (isinstance(official, float) and pd.isna(official)) else float(official),
                "box_settled_side": box_result,
                "gamma_matches_box": match_ok if gamma_str and box_result else None,
                "volume": market.get("volume"),
                "closed": bool(market.get("closed")) if market.get("closed") is not None else None,
                "training_feature": False,
                "edge_claim_allowed": False,
            }
        )
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=LANE_ROOT)
    args = parser.parse_args()
    root = args.root.resolve()
    assert_not_lane05_path(root)

    markets_path = root / "data" / "canonical" / "polymarket-player-props.parquet"
    outcomes_path = root / "data" / "canonical" / "player-prop-outcomes.parquet"
    if not markets_path.exists() or not outcomes_path.exists():
        raise FileNotFoundError("need polymarket-player-props.parquet and player-prop-outcomes.parquet")

    table = join_tables(pd.read_parquet(markets_path), pd.read_parquet(outcomes_path))
    out = root / "data" / "canonical" / "gamma-box-settlement.parquet"
    assert_lane06_write_allowed(out, root=root)
    table.to_parquet(out, index=False)

    comparable = table.loc[table["gamma_settled_side"].notna() & table["box_settled_side"].notna()]
    matched = comparable.loc[comparable["gamma_matches_box"] == True]  # noqa: E712
    report = {
        "output": str(out.relative_to(root)).replace("\\", "/"),
        "game_scope_joined_identity_rows": int(len(table)),
        "join_status": table["join_status"].value_counts().to_dict() if not table.empty else {},
        "gamma_settled_with_box": int(len(comparable)),
        "gamma_matches_box": int(len(matched)),
        "gamma_disagrees_box": int((comparable["gamma_matches_box"] == False).sum()),  # noqa: E712
        "by_family_comparable": comparable.groupby("prop_family").size().to_dict() if not comparable.empty else {},
        "training_feature": False,
        "edge_claim_allowed": False,
        "roi_reported": False,
        "retrieved_at_utc": utc_now().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "note": (
            "Paper check only. Gamma Yes/No and Over/Under are aliased. "
            "Anytime TD label is rush+receiving+ST TDs, not defensive scores."
        ),
    }
    report_path = root / "reports" / "gamma-box-settlement-latest.json"
    assert_lane06_write_allowed(report_path, root=root)
    write_json(report_path, report)
    print(json.dumps({"ok": True, **{k: report[k] for k in (
        "game_scope_joined_identity_rows",
        "gamma_settled_with_box",
        "gamma_matches_box",
        "gamma_disagrees_box",
        "join_status",
        "output",
    )}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
