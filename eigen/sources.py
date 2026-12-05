"""One function per data provider. Each returns tidy rows: area (ISO3 or XM) | period | value."""
from __future__ import annotations

import os

import pandas as pd

from .config import COUNTRIES, START_PERIOD, Series
from .http import FetchError, Fetcher
from .sdmx import parse_fred_json, parse_imf_datamapper, parse_sdmx_csv

OECD_BASE = "https://sdmx.oecd.org/public/rest/data"
BIS_BASE = "https://stats.bis.org/api/v1/data"
IMF_DM_BASE = "https://www.imf.org/external/datamapper/api/v1"
FRED_BASE = "https://api.stlouisfed.org/fred/series/observations"

ISO2_TO_ISO3 = {iso2: iso3 for iso3, (iso2, _) in COUNTRIES.items()}
SDMX_CSV = {"Accept": "application/vnd.sdmx.data+csv;version=1.0.0"}


def fetch_oecd(s: Series, f: Fetcher) -> pd.DataFrame:
    url = f"{OECD_BASE}/{s.flow}/{s.key}"
    params = {"startPeriod": START_PERIOD, "format": "csvfile"}
    text, _ = f.get("oecd", s.id, url, params=params)
    return parse_sdmx_csv(text, s.filters)


def fetch_bis(s: Series, f: Fetcher) -> pd.DataFrame:
    url = f"{BIS_BASE}/{s.flow}/{s.key}/all"
    params = {"startPeriod": START_PERIOD, "detail": "dataonly", "format": "csv"}
    try:
        text, _ = f.get("bis", s.id, url, params=params, headers=SDMX_CSV)
        df = parse_sdmx_csv(text, s.filters)
    except (FetchError, ValueError):
        # Some API versions reject `format=`; ask via the Accept header only.
        params.pop("format")
        text, _ = f.get("bis", s.id, url, params=params, headers=SDMX_CSV, force=True)
        df = parse_sdmx_csv(text, s.filters)
    df["area"] = df["area"].map(lambda a: "XM" if a == "XM" else ISO2_TO_ISO3.get(a))
    return df.dropna(subset=["area"])


def fetch_imf_dm(s: Series, f: Fetcher) -> pd.DataFrame:
    text, _ = f.get("imf", s.id, f"{IMF_DM_BASE}/{s.flow}", ext="json")
    df = parse_imf_datamapper(text, s.flow)
    return df[df["area"].isin(COUNTRIES)]


def fetch_fred(s: Series, f: Fetcher) -> pd.DataFrame:
    key = os.environ.get("FRED_API_KEY")
    if not key:
        raise FetchError("FRED_API_KEY not set — skipped (optional fallback)")
    frames = []
    for iso3, (iso2, _) in COUNTRIES.items():
        code = s.flow.format(iso2=iso2)
        params = {"series_id": code, "api_key": key, "file_type": "json",
                  "observation_start": f"{START_PERIOD}-01-01"}
        try:
            text, _ = f.get("fred", f"{s.id}_{iso3}", FRED_BASE, params=params, ext="json")
        except FetchError:
            continue  # FRED simply lacks some countries
        frames.append(parse_fred_json(text, iso3))
    if not frames:
        raise FetchError("FRED returned nothing for any country")
    return pd.concat(frames, ignore_index=True)


FETCHERS = {"oecd": fetch_oecd, "bis": fetch_bis, "imf_dm": fetch_imf_dm, "fred": fetch_fred}


def fetch_series(s: Series, f: Fetcher) -> pd.DataFrame:
    df = FETCHERS[s.source](s, f)
    keep = set(COUNTRIES) | {"XM"}
    return df[df["area"].isin(keep)].reset_index(drop=True)
