"""Join captured NFL.com inactive articles to gsis_id. Fail closed."""



from __future__ import annotations

if __name__ == '__main__':
    raise SystemExit('Operational entrypoint is disabled in this public export. Run python demo.py for the offline synthetic example.')


import argparse
import json
import sys
from pathlib import Path

import pandas as pd

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

from common import utc_now, write_json  # noqa: E402
from gamma_player_props import build_identity_index  # noqa: E402
from lane06_paths import LANE_ROOT, assert_lane06_write_allowed, assert_not_lane05_path  # noqa: E402
from nfl_inactives import join_inactive_items, parse_inactive_article  # noqa: E402


def latest_capture(root: Path) -> Path:
    pointer = root / "data" / "raw" / "nfl-inactives" / "latest.json"
    if not pointer.exists():
        raise FileNotFoundError(f"missing inactives capture pointer: {pointer}")
    payload = json.loads(pointer.read_text(encoding="utf-8"))
    capture_dir = root / payload["capture_dir"]
    assert_not_lane05_path(capture_dir)
    return capture_dir


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=LANE_ROOT)
    parser.add_argument("--capture-dir", type=Path, default=None)
    parser.add_argument(
        "--allow-empty",
        action="store_true",
        help="Write empty canonical parquet when capture has no HTML yet (ops-friendly).",
    )
    args = parser.parse_args()
    root = args.root.resolve()
    assert_not_lane05_path(root)

    try:
        capture_dir = args.capture_dir.resolve() if args.capture_dir else latest_capture(root)
    except FileNotFoundError:
        if args.allow_empty:
            out = root / "data" / "canonical" / "nfl-inactives.parquet"
            assert_lane06_write_allowed(out, root=root)
            out.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame([]).to_parquet(out, index=False)
            report = {
                "retrieved_at_utc": utc_now().strftime("%Y-%m-%dT%H:%M:%SZ"),
                "rows": 0,
                "joined": 0,
                "skipped": True,
                "reason": "missing_capture_pointer",
                "usable_as_pregame_starter": False,
                "training_feature": False,
                "output": str(out.relative_to(root)).replace("\\", "/"),
                "note": "No inactives capture yet. Desk continues without voids.",
            }
            write_json(root / "reports" / "nfl-inactives-build-latest.json", report)
            print(json.dumps({"ok": True, "skipped": True, "rows": 0}))
            return 0
        raise

    identity_path = root / "data" / "canonical" / "player-identity.parquet"
    if not identity_path.exists():
        raise FileNotFoundError(f"missing {identity_path}")
    identity = pd.read_parquet(identity_path)
    index = build_identity_index(identity.to_dict(orient="records"))

    articles_dir = capture_dir / "articles"
    rows: list[dict[str, object]] = []
    article_reports: list[dict[str, object]] = []
    html_files = sorted(articles_dir.glob("*.html")) if articles_dir.is_dir() else []
    if not html_files and not args.allow_empty:
        raise FileNotFoundError(f"no inactive HTML under {articles_dir}")
    for html_path in html_files:
        html = html_path.read_text(encoding="utf-8", errors="replace")
        url = f"https://www.nfl.com/news/{html_path.stem}"
        parsed = parse_inactive_article(html, url)
        joined = join_inactive_items(parsed["items"], index)
        article_reports.append(
            {
                "file": html_path.name,
                "date_published": parsed["date_published"],
                "item_count": parsed["item_count"],
                "joined": int(sum(1 for row in joined if row.get("identity_status") == "JOINED")),
                "missing_identity": int(
                    sum(1 for row in joined if row.get("identity_status") == "MISSING_IDENTITY")
                ),
                "ambiguous_identity": int(
                    sum(1 for row in joined if row.get("identity_status") == "AMBIGUOUS_IDENTITY")
                ),
            }
        )
        for item in joined:
            rows.append(
                {
                    "source_url": parsed["url"],
                    "source_file": html_path.name,
                    "date_published": parsed["date_published"],
                    "date_modified": parsed["date_modified"],
                    "headline": parsed["headline"],
                    "team": item.get("team"),
                    "position": item.get("position"),
                    "display_name_raw": item.get("display_name_raw"),
                    "player_id": item.get("player_id"),
                    "identity_status": item.get("identity_status"),
                    "identity_display_name": item.get("identity_display_name"),
                    "usable_as_pregame_starter": False,
                    "training_feature": False,
                }
            )

    table = pd.DataFrame(rows)
    out = root / "data" / "canonical" / "nfl-inactives.parquet"
    assert_lane06_write_allowed(out, root=root)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out, index=False)

    manifest_path = capture_dir / "manifest.json"
    capture_slate = "sunday_and_midweek"
    if manifest_path.is_file():
        try:
            capture_slate = str(json.loads(manifest_path.read_text(encoding="utf-8")).get("slate") or capture_slate)
        except Exception:
            pass

    report = {
        "retrieved_at_utc": utc_now().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "capture_dir": str(capture_dir.relative_to(root)).replace("\\", "/"),
        "rows": int(len(table)),
        "joined": int((table["identity_status"] == "JOINED").sum()) if not table.empty else 0,
        "missing_identity": int((table["identity_status"] == "MISSING_IDENTITY").sum()) if not table.empty else 0,
        "ambiguous_identity": int((table["identity_status"] == "AMBIGUOUS_IDENTITY").sum()) if not table.empty else 0,
        "usable_as_pregame_starter": False,
        "training_feature": False,
        "slate": capture_slate,
        "articles": article_reports,
        "output": str(out.relative_to(root)).replace("\\", "/"),
        "skipped": bool(table.empty and args.allow_empty),
        "note": (
            "Listed inactive only. Not being on the list is not proof of a starter. "
            "Use a row as a pregame void only when date_published is strictly before kickoff."
            + (" Empty capture — no voids yet." if table.empty else "")
        ),
    }
    report_path = root / "reports" / "nfl-inactives-build-latest.json"
    assert_lane06_write_allowed(report_path, root=root)
    write_json(report_path, report)
    print(
        json.dumps(
            {
                "ok": True,
                "rows": report["rows"],
                "joined": report["joined"],
                "empty": bool(table.empty),
                "output": str(out),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
