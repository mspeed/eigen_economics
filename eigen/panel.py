"""Build the quarterly panel (for fitting) and the live table (for projecting).

Pipeline per series and country:
  native observations -> derive (e.g. index -> % y/y) at native frequency
    -> (a) complete quarters only      -> panel
    -> (b) latest available value      -> live table
Then indicators are merged across series by priority (gaps filled quarter by
quarter, provenance kept) and scaled for PCA (slog, minus100, ...).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from .config import AREA_OVERRIDES, COUNTRIES, INDICATORS, INDICATOR_NAMES

PERIODS_PER_YEAR = {"M": 12, "Q": 4, "A": 1}
PANDAS_FREQ = {"M": "M", "Q": "Q", "A": "Y"}


def to_periods(periods: pd.Series, freq: str) -> pd.PeriodIndex:
    return pd.PeriodIndex(periods.astype(str), freq=PANDAS_FREQ[freq])


def derive(x: pd.Series, how: str | None, freq: str) -> pd.Series:
    """x is indexed by a regular PeriodIndex at its native frequency."""
    if how is None:
        return x
    full = x.reindex(pd.period_range(x.index.min(), x.index.max(), freq=x.index.freq))
    lag = PERIODS_PER_YEAR[freq]
    if how == "pct_yoy":
        out = 100 * (full / full.shift(lag) - 1)
    elif how == "logdiff_yoy":
        out = 100 * np.log(full / full.shift(lag))
    else:
        raise ValueError(f"unknown derive {how!r}")
    return out.dropna()


def to_quarterly(x: pd.Series, freq: str) -> pd.Series:
    """Native -> quarterly. Monthly: mean of complete quarters only. Annual: held for all 4 quarters."""
    if x.empty:
        return x
    if freq == "Q":
        return x
    if freq == "M":
        q = x.index.asfreq("Q")
        g = x.groupby(q)
        means, counts = g.mean(), g.count()
        return means[counts == 3]
    if freq == "A":
        rows = {}
        for year, v in x.items():
            for qn in range(1, 5):
                rows[pd.Period(f"{year.year}Q{qn}", freq="Q")] = v
        return pd.Series(rows).sort_index()
    raise ValueError(freq)


def last_complete_quarter(as_of: date) -> pd.Period:
    return pd.Period(as_of, freq="Q") - 1


def scale(values: pd.Series | float, transform: str):
    if transform == "none":
        return values
    if transform == "slog":
        return np.sign(values) * np.log1p(np.abs(values))
    if transform == "minus100":
        return values - 100
    raise ValueError(transform)


def unscale(values: pd.Series | float, transform: str):
    """Inverse of `scale`: back to natural units (%, index points, ...)."""
    if transform == "none":
        return values
    if transform == "slog":
        return np.sign(values) * np.expm1(np.abs(values))
    if transform == "minus100":
        return values + 100
    raise ValueError(transform)


@dataclass
class Built:
    panel_raw: pd.DataFrame  # indicator units, index (country, quarter)
    panel: pd.DataFrame  # scaled for PCA
    provenance: pd.DataFrame  # series used per cell
    live: pd.DataFrame  # long live table
    live_row: pd.DataFrame  # wide, scaled: one row per country to project


def _candidates(obs: pd.DataFrame, as_of: date) -> list[dict]:
    """One candidate per (series, country), including euro-area expansions.

    Observations for periods starting after `as_of` (e.g. WEO projections) are dropped.
    """
    from .config import SERIES
    derive_by_id = {s.id: s.derive for s in SERIES}
    out = []
    for (sid, country), g in obs.groupby(["series_id", "country"]):
        first = g.iloc[0]
        freq, ind = first["freq"], first["indicator"]
        x = pd.Series(g["value"].to_numpy(dtype=float), index=to_periods(g["period"], freq))
        x = x[~x.index.duplicated()].sort_index()
        x = x[x.index.start_time <= pd.Timestamp(as_of)]
        if x.empty:
            continue
        x = derive(x, derive_by_id.get(sid), freq)
        targets = [(country, float(first["priority"]))]
        if country == "XM":  # expand euro-area values to members, ranked just below own data
            targets = [(c, float(first["priority"]) + 0.5)
                       for c, area in AREA_OVERRIDES.get(ind, {}).items() if area == "XM"]
        for c, prio in targets:
            if c in COUNTRIES and not x.empty:
                out.append({"series_id": sid if country != "XM" else f"{sid}[XM]",
                            "indicator": ind, "country": c, "freq": freq, "priority": prio,
                            "native": x})
    return out


def build(obs: pd.DataFrame, as_of: date | None = None) -> Built:
    as_of = as_of or date.today()
    end_q = last_complete_quarter(as_of)
    obs = obs.dropna(subset=["value"])
    cands = _candidates(obs, as_of)

    quarters = pd.period_range(pd.Period("1995Q1", freq="Q"), end_q, freq="Q")
    idx = pd.MultiIndex.from_product([list(COUNTRIES), quarters], names=["country", "quarter"])
    raw = pd.DataFrame(index=idx, columns=INDICATOR_NAMES, dtype=float)
    prov = pd.DataFrame(index=idx, columns=INDICATOR_NAMES, dtype=object)
    live_rows = []
    now_q = pd.Period(as_of, freq="Q")

    for ind in INDICATOR_NAMES:
        for c in COUNTRIES:
            cs = sorted((k for k in cands if k["indicator"] == ind and k["country"] == c),
                        key=lambda k: k["priority"])
            # (a) panel: fill quarter by quarter in priority order
            for k in cs:
                q = to_quarterly(k["native"], k["freq"])
                q = q[(q.index >= quarters[0]) & (q.index <= end_q)]
                if q.empty:
                    continue
                cells = pd.MultiIndex.from_arrays([[c] * len(q), q.index])
                empty = raw.loc[cells, ind].isna().to_numpy()
                raw.loc[cells[empty], ind] = q.to_numpy()[empty]
                labels = np.array([k["series_id"]] * len(q), dtype=object)
                if k["freq"] == "A":  # current-year WEO figures are IMF estimates
                    labels[np.asarray(q.index.year >= as_of.year)] = k["series_id"] + "~est"
                prov.loc[cells[empty], ind] = labels[empty]
            # (b) live: best-priority series that is not far staler than the freshest
            if cs:
                last_q = {id(k): pd.Period(k["native"].index[-1].end_time, freq="Q") for k in cs}
                freshest = max(last_q.values())
                pick = next(k for k in cs if (freshest - last_q[id(k)]).n <= 8)
                period = pick["native"].index[-1]
                live_rows.append({
                    "country": c, "indicator": ind, "value": float(pick["native"].iloc[-1]),
                    "period": str(period), "freq": pick["freq"], "series_id": pick["series_id"],
                    "age_quarters": (now_q - pd.Period(period.end_time, freq="Q")).n,
                })

    panel = raw.copy()
    for i in INDICATORS:
        panel[i.name] = scale(raw[i.name], i.transform)

    live = pd.DataFrame(live_rows)
    if not live.empty:
        tf = {i.name: i.transform for i in INDICATORS}
        live["scaled"] = [scale(v, tf[ind]) for v, ind in zip(live["value"], live["indicator"])]
        live_row = live.pivot(index="country", columns="indicator", values="scaled")
        live_row = live_row.reindex(index=list(COUNTRIES), columns=INDICATOR_NAMES)
    else:
        live_row = pd.DataFrame(index=list(COUNTRIES), columns=INDICATOR_NAMES, dtype=float)
    return Built(raw, panel, prov, live, live_row)


def write(b: Built, out_dir) -> None:
    from pathlib import Path
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    def flat(df):
        d = df.reset_index()
        d["quarter"] = d["quarter"].astype(str)
        return d

    flat(b.panel_raw).to_csv(out / "panel_quarterly_raw.csv", index=False)
    flat(b.panel).to_csv(out / "panel_quarterly.csv", index=False)
    flat(b.provenance).to_csv(out / "provenance.csv", index=False)
    b.live.to_csv(out / "live_table.csv", index=False)
    b.live_row.reset_index().to_csv(out / "live_row.csv", index=False)
