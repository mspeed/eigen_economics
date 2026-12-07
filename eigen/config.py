"""Everything you are likely to want to edit lives here.

- COUNTRIES: the economies in the panel (ISO3 -> ISO2 + name).
- INDICATORS: the 13 panel columns, how they are scaled for the PCA.
- SERIES: where each indicator comes from. Several series can feed one
  indicator; lower `priority` wins, higher ones only fill gaps
  (quarter by quarter, per country). Provenance is recorded per cell.

If an OECD key stops working, open the dataset in https://data-explorer.oecd.org,
pick the filters, click "Developer API" and paste the key part of the URL here.
"""
from __future__ import annotations

from dataclasses import dataclass, field

START_PERIOD = "1995"  # earliest data requested

# ISO3 -> (ISO2, name). Top 20 by 2026 nominal GDP (IMF WEO Oct 2026), minus the two
# in DROPPED_COUNTRIES below.
COUNTRIES: dict[str, tuple[str, str]] = {
    "USA": ("US", "United States"),
    "CHN": ("CN", "China"),
    "DEU": ("DE", "Germany"),
    "JPN": ("JP", "Japan"),
    "GBR": ("GB", "United Kingdom"),
    "IND": ("IN", "India"),
    "FRA": ("FR", "France"),
    "ITA": ("IT", "Italy"),
    "BRA": ("BR", "Brazil"),
    "CAN": ("CA", "Canada"),
    "KOR": ("KR", "South Korea"),
    "MEX": ("MX", "Mexico"),
    "AUS": ("AU", "Australia"),
    "ESP": ("ES", "Spain"),
    "TUR": ("TR", "Türkiye"),
    "IDN": ("ID", "Indonesia"),
    "NLD": ("NL", "Netherlands"),
    "CHE": ("CH", "Switzerland"),
}

# Left out for now: too many gaps (no OECD CLI, core CPI, 10y yield or equities, and
# patchy everything else since 2022). Move back into COUNTRIES to re-include.
DROPPED_COUNTRIES: dict[str, tuple[str, str]] = {
    "RUS": ("RU", "Russia"),
    "SAU": ("SA", "Saudi Arabia"),
}

# Euro-area members share the ECB policy rate (BIS code XM).
EURO_AREA = {"DEU", "FRA", "ITA", "ESP", "NLD"}


@dataclass(frozen=True)
class Indicator:
    name: str
    label: str
    block: str
    # Scaling applied after merging sources, before PCA:
    #   none      - leave as is
    #   slog      - sign(x) * log(1 + |x|): tames Türkiye-style extremes
    #   minus100  - centre an index on 100 (OECD CLI)
    transform: str = "none"
    units: str = ""


INDICATORS: list[Indicator] = [
    Indicator("gdp_growth", "Real GDP growth", "growth", units="% y/y"),
    Indicator("cli", "OECD leading indicator", "growth", "minus100", units="index-100"),
    Indicator("unemployment", "Unemployment rate", "jobs", units="% of labour force"),
    Indicator("cpi_headline", "Headline inflation", "prices", "slog", units="slog(% y/y)"),
    Indicator("cpi_core", "Core inflation", "prices", "slog", units="slog(% y/y)"),
    Indicator("policy_rate", "Policy rate", "money", "slog", units="slog(%)"),
    Indicator("yield_10y", "10-year bond yield", "money", "slog", units="slog(%)"),
    Indicator("credit_gap", "Credit-to-GDP gap", "credit", units="pp of GDP"),
    Indicator("house_prices", "Real house prices", "credit", units="% y/y"),
    Indicator("current_account", "Current account", "external", units="% of GDP"),
    Indicator("reer", "Real effective exchange rate", "external", units="% y/y"),
    Indicator("budget_balance", "Budget balance", "government", units="% of GDP"),
    Indicator("equity_return", "Stock market return", "markets", units="log % y/y"),
]
INDICATOR_NAMES = [i.name for i in INDICATORS]


@dataclass(frozen=True)
class Series:
    id: str
    indicator: str
    source: str  # oecd | bis | imf_dm | fred
    freq: str  # native frequency: M, Q or A
    flow: str = ""  # SDMX dataflow, or IMF/FRED code
    key: str = ""  # SDMX key; leave the area position empty for "all"
    priority: int = 1
    # Turn the native series into indicator units, at native frequency:
    #   None | "pct_yoy" (index -> % y/y) | "logdiff_yoy" (100*ln ratio y/y)
    derive: str | None = None
    # Keep only rows whose columns match (ignored if a column is absent).
    filters: dict[str, str] = field(default_factory=dict)
    note: str = ""


OECD_PRICES_2018 = "OECD.SDD.TPS,DSD_PRICES_COICOP2018@DF_PRICES_C2018_ALL"
OECD_PRICES_1999 = "OECD.SDD.TPS,DSD_PRICES@DF_PRICES_ALL"
OECD_QNA = "OECD.SDD.NAD,DSD_NAMAIN1@DF_QNA_EXPENDITURE_GROWTH_OECD"
OECD_CLI = "OECD.SDD.STES,DSD_STES@DF_CLI"
OECD_FIN = "OECD.SDD.STES,DSD_STES@DF_FINMARK"
OECD_UNE_M = "OECD.SDD.TPS,DSD_LFS@DF_IALFS_UNE_M"
OECD_UNE_INDIC = "OECD.SDD.TPS,DSD_LFS@DF_IALFS_INDIC"

SERIES: list[Series] = [
    # --- growth ---
    Series("oecd_gdp", "gdp_growth", "oecd", "Q", OECD_QNA,
           "Q.Y..S1.S1.B1GQ._Z._Z._Z.PC.L.GY.T0102"),
    Series("imf_gdp", "gdp_growth", "imf_dm", "A", "NGDP_RPCH", priority=9,
           note="Annual WEO fallback"),
    Series("oecd_cli", "cli", "oecd", "M", OECD_CLI, ".M.LI...AA...H",
           filters={"UNIT_MEASURE": "IX"}),
    # --- jobs ---
    Series("oecd_unemp_m", "unemployment", "oecd", "M", OECD_UNE_M,
           ".UNE_LF_M...Y._T.Y_GE15..M", filters={"UNIT_MEASURE": "PT_LF_SUB"}),
    Series("oecd_unemp_q", "unemployment", "oecd", "Q", OECD_UNE_INDIC,
           ".UNE_LF_M...Y._T.Y_GE15..Q", priority=2,
           filters={"UNIT_MEASURE": "PT_LF_SUB"}),
    Series("imf_unemp", "unemployment", "imf_dm", "A", "LUR", priority=9),
    # --- prices ---
    Series("oecd_cpi_2018", "cpi_headline", "oecd", "M", OECD_PRICES_2018,
           ".M.N.CPI.PA._T.N.GY"),
    Series("oecd_cpi_1999", "cpi_headline", "oecd", "M", OECD_PRICES_1999,
           ".M.N.CPI.PA._T.N.GY", priority=2),
    Series("imf_cpi", "cpi_headline", "imf_dm", "A", "PCPIPCH", priority=9),
    Series("oecd_core_2018", "cpi_core", "oecd", "M", OECD_PRICES_2018,
           ".M.N.CPI.PA._TXCP01_NRG.N.GY"),
    Series("oecd_core_1999", "cpi_core", "oecd", "M", OECD_PRICES_1999,
           ".M.N.CPI.PA._TXCP01_NRG.N.GY", priority=2),
    # --- money ---
    Series("bis_policy", "policy_rate", "bis", "M", "WS_CBPOL", "M."),
    Series("oecd_10y", "yield_10y", "oecd", "M", OECD_FIN, ".M.IRLT.PA._Z._Z._Z._Z.N"),
    Series("fred_10y", "yield_10y", "fred", "M", "IRLTLT01{iso2}M156N", priority=2,
           note="Needs FRED_API_KEY; skipped otherwise"),
    # --- credit & housing ---
    Series("bis_credit_gap", "credit_gap", "bis", "Q", "WS_CREDIT_GAP", "Q..P.A.C"),
    Series("bis_house", "house_prices", "bis", "Q", "WS_SPP", "Q..R.771"),
    # --- external ---
    Series("imf_ca", "current_account", "imf_dm", "A", "BCA_NGDPD"),
    Series("bis_reer", "reer", "bis", "M", "WS_EER", "M.R.B.", derive="pct_yoy"),
    # --- government ---
    Series("imf_budget", "budget_balance", "imf_dm", "A", "GGXCNL_NGDP"),
    # --- markets ---
    Series("oecd_equity", "equity_return", "oecd", "M", OECD_FIN,
           ".M.SHARE.IX._Z._Z._Z._Z.N", derive="logdiff_yoy"),
]

# Indicators that are national for euro members but area-wide at source.
AREA_OVERRIDES = {"policy_rate": {c: "XM" for c in EURO_AREA}}

# Rolling PCA (eigen/analysis.py). Pooled across countries, in levels: we want to say
# what kind of economy each country is, not just how it differs from its own normal.
ANALYSIS = {
    "window_quarters": 20,  # 5 years x 18 countries ~ 360 rows per fit
    "n_components": 5,  # eigen-economies tracked over time
    "max_missing_per_row": 4,  # rows with more gaps are left out of the fit
    "first_window_end": "1999Q4",
    # Quarters per effectively independent observation, for the blur test
    # (successive quarters of one country are strongly autocorrelated).
    "autocorr_quarters": 4,
}

# Archetypal analysis (eigen/archetypes.py): one fixed fit over the whole history, so a
# country's percentages are comparable across decades.
ARCHETYPES = {
    # 5 rather than the elbow (4): the curve is smooth, and the 5th corner is a distinct,
    # readable type (the credit boom). Set "auto" to take the elbow instead.
    "n_archetypes": 5,
    # Cap z-scores at ±3σ: corners sit at extremes, and uncapped, single crisis quarters
    # (Indonesia 1998) each claim a whole archetype.
    "clip_sigma": 3.0,
    "k_min": 2,
    "k_max": 8,
    "restarts_scan": 5,  # per k while scanning
    "restarts_final": 20,  # for the chosen k
    "seed": 0,  # fixed, so reruns on the same data give the same archetypes
}
