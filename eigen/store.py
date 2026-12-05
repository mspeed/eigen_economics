"""Tidy observation store: one CSV, one row per series × country × period (latest vintage)."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .config import Series

COLUMNS = ["series_id", "indicator", "source", "freq", "priority", "country", "period", "value",
           "fetched_at"]


def obs_path(data_dir: Path) -> Path:
    return Path(data_dir) / "tidy" / "observations.csv"


def load(data_dir: Path) -> pd.DataFrame:
    p = obs_path(data_dir)
    if not p.exists():
        return pd.DataFrame(columns=COLUMNS)
    return pd.read_csv(p, dtype={"period": str})


def upsert(data_dir: Path, s: Series, rows: pd.DataFrame) -> None:
    """Replace everything stored for this series with the fresh rows."""
    current = load(data_dir)
    current = current[current["series_id"] != s.id]
    new = pd.DataFrame({
        "series_id": s.id, "indicator": s.indicator, "source": s.source, "freq": s.freq,
        "priority": s.priority, "country": rows["area"].values, "period": rows["period"].values,
        "value": rows["value"].values,
        "fetched_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    })
    out = pd.concat([current, new], ignore_index=True) if not current.empty else new
    p = obs_path(data_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    out[COLUMNS].sort_values(["series_id", "country", "period"]).to_csv(p, index=False)
