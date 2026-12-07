"""Turn source responses into one tidy shape:

    area | period | value          (period as a string like 2026-09, 2026-Q3, 2026)
"""
from __future__ import annotations

import io
import json
import logging

import pandas as pd

log = logging.getLogger(__name__)

AREA_COLUMNS = ("REF_AREA", "BORROWERS_CTY", "COUNTRY", "LOCATION")


def parse_sdmx_csv(text: str, filters: dict[str, str] | None = None) -> pd.DataFrame:
    df = pd.read_csv(io.StringIO(text), dtype=str)
    df.columns = [c.split(":")[0].strip() for c in df.columns]  # "REF_AREA: Reference area" -> REF_AREA
    area_col = next((c for c in AREA_COLUMNS if c in df.columns), None)
    if area_col is None or "TIME_PERIOD" not in df.columns or "OBS_VALUE" not in df.columns:
        raise ValueError(f"Unrecognised SDMX-CSV columns: {list(df.columns)[:15]}")

    for col, wanted in (filters or {}).items():
        if col in df.columns:
            kept = df[df[col].str.split(":").str[0].str.strip() == wanted]
            if kept.empty:
                log.warning("filter %s=%s removed every row; ignoring it", col, wanted)
            else:
                df = kept

    out = pd.DataFrame({
        "area": df[area_col].str.split(":").str[0].str.strip(),
        "period": df["TIME_PERIOD"].str.strip(),
        "value": pd.to_numeric(df["OBS_VALUE"], errors="coerce"),
    }).dropna(subset=["value"])

    dupes = out.duplicated(["area", "period"]).sum()
    if dupes:
        log.warning("%d duplicate area/period rows (several series matched); keeping first", dupes)
        out = out.drop_duplicates(["area", "period"], keep="first")
    return out.reset_index(drop=True)


def parse_imf_datamapper(text: str, indicator: str) -> pd.DataFrame:
    payload = json.loads(text)
    by_country = payload.get("values", {}).get(indicator, {})
    rows = [
        (iso3, str(year), val)
        for iso3, years in by_country.items()
        for year, val in years.items()
        if val is not None
    ]
    return pd.DataFrame(rows, columns=["area", "period", "value"]).astype({"value": float})


def parse_fred_json(text: str, area: str) -> pd.DataFrame:
    obs = json.loads(text).get("observations", [])
    df = pd.DataFrame(obs)
    if df.empty:
        return pd.DataFrame(columns=["area", "period", "value"])
    return pd.DataFrame({
        "area": area,
        "period": df["date"].str[:7],  # monthly: YYYY-MM
        "value": pd.to_numeric(df["value"], errors="coerce"),
    }).dropna(subset=["value"])
