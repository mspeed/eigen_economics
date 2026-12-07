"""Command line:  python -m eigen <command>

  fetch    download every series (cached for 24h; --refresh to force)
  build    turn stored observations into the quarterly panel + live table
  analyse  rolling PCA on the panel: eigen-economies, drift, country weights
  archetypes  fixed archetypal analysis: corner types and % mixtures per country
  run      fetch, build, analyse, then archetypes (the usual one)
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from . import analysis, archetypes, panel, report, store
from .config import SERIES
from .http import FetchError, Fetcher
from .sources import fetch_series

log = logging.getLogger("eigen")


def cmd_fetch(args) -> pd.DataFrame:
    f = Fetcher(args.data_dir, max_age_hours=args.max_age, refresh=args.refresh)
    results = []
    for s in SERIES:
        if args.only and s.id not in args.only and s.indicator not in args.only:
            continue
        try:
            rows = fetch_series(s, f)
            if rows.empty:
                raise FetchError("query worked but no rows for our countries")
            store.upsert(args.data_dir, s, rows)
            status, latest = "ok", rows["period"].max()
            stale = [why for sid, why in f.stale.items() if sid == s.id or sid.startswith(s.id + "_")]
            if stale:
                status = f"STALE: {stale[0]}"
        except Exception as e:  # keep going; one bad key shouldn't stop the run
            # Observations from earlier runs stay in the store; the build will use them.
            rows, status, latest = pd.DataFrame(columns=["area"]), f"FAILED: {e}"[:200], ""
        results.append({"series_id": s.id, "status": status, "rows": len(rows),
                        "countries": rows["area"].nunique(), "latest": latest})
        print(f"  {s.id:<16} {status[:70]:<70} {len(rows):>7} rows  latest {latest}")
    fetch_log = pd.DataFrame(results)
    out = Path(args.data_dir) / "fetch_log.csv"
    fetch_log.to_csv(out, index=False)
    return fetch_log


def cmd_build(args, fetch_log: pd.DataFrame | None = None) -> None:
    obs = store.load(args.data_dir)
    if obs.empty:
        raise SystemExit("No observations stored yet — run `python -m eigen fetch` first.")
    if fetch_log is None and (Path(args.data_dir) / "fetch_log.csv").exists():
        fetch_log = pd.read_csv(Path(args.data_dir) / "fetch_log.csv")
    b = panel.build(obs)
    out = Path(args.data_dir) / "panel"
    panel.write(b, out)
    rep = report.write(b, args.data_dir, fetch_log)
    n = b.panel.dropna(how="all").shape[0]
    print(f"\nPanel: {n} country-quarters with data → {out}/panel_quarterly.csv")
    print(f"Live table: {len(b.live)} cells → {out}/live_table.csv")
    print(f"Coverage report → {rep}")


def cmd_analyse(args) -> None:
    out = analysis.run(args.data_dir)
    print(f"Analysis → {out}/ (start with summary.md)")


def cmd_archetypes(args) -> None:
    out = archetypes.run(args.data_dir)
    print(f"Archetypes → {out}/ (start with summary.md)")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="eigen", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["fetch", "build", "analyse", "archetypes", "run"])
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--refresh", action="store_true", help="ignore the 24h cache")
    p.add_argument("--max-age", type=float, default=24, help="cache age in hours")
    p.add_argument("--only", nargs="*", help="series ids or indicator names to fetch")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")

    if args.command in ("fetch", "run"):
        print("Fetching…")
        fl = cmd_fetch(args)
        if args.command == "run":
            cmd_build(args, fl)
            cmd_analyse(args)
            cmd_archetypes(args)
    elif args.command == "build":
        cmd_build(args)
    elif args.command == "analyse":
        cmd_analyse(args)
    else:
        cmd_archetypes(args)
