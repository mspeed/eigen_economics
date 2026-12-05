"""Coverage report: what we have, how fresh, and where fallbacks were used."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .config import COUNTRIES, INDICATOR_NAMES
from .panel import Built

SHORT = {"gdp_growth": "GDP", "cli": "CLI", "unemployment": "Unemp", "cpi_headline": "CPI",
         "cpi_core": "Core", "policy_rate": "Policy", "yield_10y": "10y", "credit_gap": "Credit",
         "house_prices": "House", "current_account": "CA", "reer": "REER",
         "budget_balance": "Budget", "equity_return": "Equity"}


def _fmt_period(period: str, freq: str) -> str:
    if freq == "M":
        return pd.Period(period, freq="M").strftime("%b %y")
    if freq == "Q":
        return period.replace("-", "")
    return period


def coverage_markdown(b: Built, fetch_log: pd.DataFrame | None = None) -> str:
    lines = [f"# Coverage report — {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC", ""]

    if fetch_log is not None and not fetch_log.empty:
        lines += ["## Fetch results", "", "| series | status | rows | countries | latest |",
                  "|---|---|---|---|---|"]
        for r in fetch_log.itertuples():
            lines.append(f"| {r.series_id} | {r.status} | {r.rows} | {r.countries} | {r.latest} |")
        lines.append("")

    lines += ["## Live table: latest period per country × indicator", "",
              "`*` = filled from a fallback source, `—` = missing. Age is shown when ≥ 2 quarters old.", ""]
    hdr = "| country | " + " | ".join(SHORT[i] for i in INDICATOR_NAMES) + " |"
    lines += [hdr, "|" + "---|" * (len(INDICATOR_NAMES) + 1)]
    live = b.live.set_index(["country", "indicator"]) if not b.live.empty else None
    from .config import SERIES
    primary = {}
    for s in sorted(SERIES, key=lambda s: s.priority):
        primary.setdefault(s.indicator, s.id)
    for c, (_, name) in COUNTRIES.items():
        cells = []
        for ind in INDICATOR_NAMES:
            if live is None or (c, ind) not in live.index:
                cells.append("—")
                continue
            r = live.loc[(c, ind)]
            txt = _fmt_period(str(r["period"]), r["freq"])
            if not str(r["series_id"]).startswith(primary[ind]):
                txt += "*"
            if r["age_quarters"] >= 2:
                txt += f" ({int(r['age_quarters'])}q)"
            cells.append(txt)
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines.append("")

    filled = b.panel_raw.notna()
    recent = filled[filled.index.get_level_values("quarter") >= filled.index.get_level_values("quarter").max() - 19]
    pct = (100 * recent.groupby(level="country").mean()).round(0).astype(int)
    lines += ["## Panel completeness, last 20 quarters (% of cells filled)", "",
              hdr, "|" + "---|" * (len(INDICATOR_NAMES) + 1)]
    for c, (_, name) in COUNTRIES.items():
        lines.append(f"| {name} | " + " | ".join(str(pct.loc[c, i]) for i in INDICATOR_NAMES) + " |")
    lines.append("")
    return "\n".join(lines)


def write(b: Built, out_dir, fetch_log: pd.DataFrame | None = None) -> Path:
    p = Path(out_dir) / "coverage.md"
    p.write_text(coverage_markdown(b, fetch_log), encoding="utf-8")
    return p
