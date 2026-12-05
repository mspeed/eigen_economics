"""Offline tests: a fake HTTP session serves synthetic OECD/BIS/IMF responses."""
from __future__ import annotations

import json
from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from eigen import panel, report, store
from eigen.cli import cmd_build, cmd_fetch
from eigen.config import COUNTRIES
from eigen.sdmx import parse_imf_datamapper, parse_sdmx_csv

AS_OF = date(2026, 11, 21)
ISO3 = list(COUNTRIES)
ISO2 = [v[0] for v in COUNTRIES.values()]
rng = np.random.default_rng(0)


def months(start="2018-01", end="2026-10"):
    return [str(p) for p in pd.period_range(start, end, freq="M")]


def quarters(start="2018Q1", end="2026Q3"):
    return [f"{p.year}-Q{p.quarter}" for p in pd.period_range(start, end, freq="Q")]


def oecd_csv(areas, periods, value_fn, extra_cols=None):
    """Mimic OECD 'csvfile' output (STRUCTURE columns, dims, TIME_PERIOD, OBS_VALUE)."""
    rows = []
    for a in areas:
        for p in periods:
            r = {"STRUCTURE": "DATAFLOW", "STRUCTURE_ID": "X", "ACTION": "I", "REF_AREA": a,
                 "FREQ": "M", **(extra_cols or {}), "TIME_PERIOD": p, "OBS_VALUE": value_fn(a, p)}
            rows.append(r)
    return pd.DataFrame(rows).to_csv(index=False)


def bis_csv(areas, periods, value_fn, area_col="REF_AREA"):
    rows = [{"FREQ": "M", area_col: f"{a}: name", "TIME_PERIOD": p, "OBS_VALUE": value_fn(a, p)}
            for a in areas for p in periods]
    return pd.DataFrame(rows).to_csv(index=False)


def imf_json(code, value_fn):
    vals = {c: {str(y): value_fn(c, y) for y in range(2000, 2031)} for c in ISO3 + ["ARG", "SAU", "RUS"]}
    return json.dumps({"values": {code: vals}, "api": {"version": "1"}})


def noise(scale=1.0, loc=0.0):
    return lambda a, p: round(float(rng.normal(loc, scale)), 3)


def fake_routes(url: str) -> tuple[int, str]:
    oecd_areas = [c for c in ISO3 if c != "IDN"]  # pretend OECD lacks Indonesia
    if "DF_QNA" in url:
        return 200, oecd_csv(oecd_areas, quarters(), noise(2, 2))
    if "DF_CLI" in url:
        # include a duplicate-producing second unit to exercise the filter
        a = oecd_csv(oecd_areas, months(), noise(1, 100), {"UNIT_MEASURE": "IX"})
        b = oecd_csv(oecd_areas, months(), noise(1, 0), {"UNIT_MEASURE": "PC"})
        return 200, a + b.split("\n", 1)[1]
    if "DF_IALFS_UNE_M" in url:
        return 200, oecd_csv([c for c in oecd_areas if c != "CHE"], months(), noise(1, 6),
                             {"UNIT_MEASURE": "PT_LF_SUB"})
    if "DF_IALFS_INDIC" in url:
        return 200, oecd_csv(["CHE"], quarters(), noise(0.5, 4), {"UNIT_MEASURE": "PT_LF_SUB"})
    if "C2018" in url and "_TXCP01_NRG" in url:
        return 404, "NoRecordsFound"
    if "PRICES" in url:
        def cpi(a, p):
            return 45.0 if a == "TUR" else round(float(rng.normal(3, 1)), 2)
        # 2018 dataset only has recent data; 1999 dataset has the history
        per = months("2024-01") if "C2018" in url else months()
        return 200, oecd_csv(oecd_areas, per, cpi)
    if "IRLT" in url:
        return 200, oecd_csv(oecd_areas, months(), noise(1, 4))
    if "SHARE" in url:
        return 200, oecd_csv(oecd_areas, months(), lambda a, p: 100 + months().index(p))
    if "WS_CBPOL" in url:
        areas = [c for c in ISO2 if c not in ("DE", "FR", "IT", "ES", "NL")] + ["XM"]
        return 200, bis_csv(areas, months(), noise(1, 3))
    if "WS_CREDIT_GAP" in url:
        return 200, bis_csv(ISO2, quarters("2018Q1", "2026Q2"), noise(5), "BORROWERS_CTY")
    if "WS_SPP" in url:
        return 200, bis_csv(ISO2, quarters("2018Q1", "2026Q2"), noise(3))
    if "WS_EER" in url:
        return 200, bis_csv(ISO2, months(), lambda a, p: 100 * 1.01 ** months().index(p))
    if "datamapper" in url:
        code = url.rstrip("/").split("/")[-1]
        return 200, imf_json(code, lambda c, y: round(float(rng.normal(0, 3)), 2))
    return 404, "not found"


class FakeSession:
    def __init__(self):
        self.headers = {}
        self.calls = []

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append(url)
        status, text = fake_routes(url)
        return SimpleNamespace(status_code=status, text=text, url=url, headers={})


@pytest.fixture
def run(tmp_path, monkeypatch):
    sess = FakeSession()
    import eigen.cli as cli_mod
    from eigen.http import Fetcher

    orig = Fetcher.__init__

    def patched(self, *a, **k):
        k["session"] = sess
        k["pause"] = 0
        orig(self, *a, **k)

    monkeypatch.setattr(Fetcher, "__init__", patched)
    monkeypatch.setattr(panel, "date", SimpleNamespace(today=lambda: AS_OF))
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    args = SimpleNamespace(data_dir=tmp_path, max_age=24, refresh=False, only=None)
    return args, sess


def test_end_to_end(run):
    args, sess = run
    log = cmd_fetch(args)
    status = dict(zip(log.series_id, log.status))
    assert status["oecd_core_2018"].startswith("FAILED")  # 404 handled, run continued
    assert status["fred_10y"].startswith("FAILED")  # no key -> skipped
    assert status["oecd_gdp"] == "ok" and status["bis_policy"] == "ok"

    obs = store.load(args.data_dir)
    b = panel.build(obs, as_of=AS_OF)

    # quarterly grid ends at the last complete quarter
    assert b.panel.index.get_level_values("quarter").max() == pd.Period("2026Q3", freq="Q")
    q = (slice(None), pd.Period("2025Q2", freq="Q"))

    # euro members get the ECB rate, flagged as such
    assert b.provenance.loc[("DEU", pd.Period("2025Q2", freq="Q")), "policy_rate"] == "bis_policy[XM]"
    # Indonesia's GDP falls back to annual WEO
    assert b.provenance.loc[("IDN", pd.Period("2025Q2", freq="Q")), "gdp_growth"] == "imf_gdp"
    assert b.provenance.loc[("IDN", pd.Period("2026Q2", freq="Q")), "gdp_growth"] == "imf_gdp~est"
    # dropped countries never reach the panel, even though the IMF returns them
    assert not {"RUS", "SAU"} & set(b.panel.index.get_level_values("country"))
    # Switzerland unemployment from the quarterly dataset
    assert b.provenance.loc[("CHE", pd.Period("2025Q2", freq="Q")), "unemployment"] == "oecd_unemp_q"
    # CPI: 2018 dataset preferred where present, 1999 fills older history
    assert b.provenance.loc[("USA", pd.Period("2025Q2", freq="Q")), "cpi_headline"] == "oecd_cpi_2018"
    assert b.provenance.loc[("USA", pd.Period("2020Q2", freq="Q")), "cpi_headline"] == "oecd_cpi_1999"
    # slog tames Türkiye's 45% inflation
    tur = b.panel.loc[("TUR", pd.Period("2025Q2", freq="Q")), "cpi_headline"]
    assert tur == pytest.approx(np.log1p(45.0))
    # CLI filter kept the index (≈100) rows, then centred
    assert abs(b.panel.loc[q, "cli"].mean()) < 1.5
    # REER grows 1%/month -> ~12.7% y/y
    assert b.panel_raw.loc[q, "reer"].dropna().iloc[0] == pytest.approx(100 * (1.01 ** 12 - 1), rel=1e-6)
    # monthly 2026Q4 is incomplete -> not in panel, but present in the live table
    live = b.live.set_index(["country", "indicator"])
    assert live.loc[("USA", "cpi_headline"), "period"] == "2026-10"
    # WEO projections (2027+) never used
    assert live.loc[("USA", "current_account"), "period"] == "2026"
    assert b.live_row.shape == (len(COUNTRIES), 13)


def test_build_writes_outputs(run):
    args, _ = run
    log = cmd_fetch(args)
    cmd_build(args, log)
    out = args.data_dir / "panel"
    for f in ["panel_quarterly.csv", "panel_quarterly_raw.csv", "provenance.csv",
              "live_table.csv", "live_row.csv"]:
        assert (out / f).exists(), f
    md = (args.data_dir / "coverage.md").read_text()
    assert "Indonesia" in md and "FAILED" in md and "Saudi Arabia" not in md


def test_cache_prevents_refetch(run):
    args, sess = run
    cmd_fetch(args)
    n = len(sess.calls)
    cmd_fetch(args)
    assert len(sess.calls) - n == 1  # only the series that 404'd is retried
    # raw archive kept
    assert any((args.data_dir / "raw" / "oecd").iterdir())


def test_parsers_handle_label_columns():
    text = "REF_AREA: Reference area,TIME_PERIOD: Time period,OBS_VALUE: Value\nUSA: United States,2026-Q1,2.5\n"
    df = parse_sdmx_csv(text)
    assert df.iloc[0].to_dict() == {"area": "USA", "period": "2026-Q1", "value": 2.5}
    j = json.dumps({"values": {"LUR": {"USA": {"2025": 4.1, "2026": None}}}})
    assert len(parse_imf_datamapper(j, "LUR")) == 1


def test_derive_and_quarterly():
    idx = pd.period_range("2020-01", "2021-12", freq="M")
    x = pd.Series(np.arange(24, dtype=float) + 100, index=idx)
    d = panel.derive(x, "pct_yoy", "M")
    assert d.index[0] == pd.Period("2021-01", freq="M")
    q = panel.to_quarterly(x.iloc[:-1], "M")  # Dec 2021 missing -> 2021Q4 dropped
    assert pd.Period("2021Q4", freq="Q") not in q.index
    a = panel.to_quarterly(pd.Series([1.0], index=pd.PeriodIndex(["2024"], freq="Y")), "A")
    assert len(a) == 4


class ScriptedSession:
    """Serves a fixed sequence of (status, body) responses."""

    def __init__(self, responses):
        self.headers, self.responses, self.calls = {}, list(responses), 0

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls += 1
        status, text = self.responses.pop(0)
        return SimpleNamespace(status_code=status, text=text, url=url, headers={})


def _primed_fetcher(tmp_path, responses):
    from eigen.http import Fetcher
    f = Fetcher(tmp_path, session=ScriptedSession([(200, "old body")]), pause=0)
    f.get("oecd", "s1", "http://x")  # archive a copy
    return Fetcher(tmp_path, refresh=True, pause=0, session=ScriptedSession(responses))


def test_bad_key_is_not_masked_by_cache(tmp_path):
    from eigen.http import FetchError
    for resp in [(400, "bad key"), (404, "NoRecordsFound")]:
        f = _primed_fetcher(tmp_path, [resp])
        with pytest.raises(FetchError):
            f.get("oecd", "s1", "http://x")
        assert f.session.calls == 1 and not f.stale


def test_transient_failure_uses_cache_and_flags_it(tmp_path, monkeypatch):
    import eigen.http as http_mod
    monkeypatch.setattr(http_mod.time, "sleep", lambda s: None)
    f = _primed_fetcher(tmp_path, [(503, "")] * 4)
    body, from_cache = f.get("oecd", "s1", "http://x")
    assert body == "old body" and from_cache and "HTTP 503" in f.stale["s1"]
