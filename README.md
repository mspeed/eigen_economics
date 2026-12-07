# Eigen-economies

Pulls 13 macro indicators for 18 of the 20 largest economies (Russia and Saudi Arabia are
left out for now, see `DROPPED_COUNTRIES` in `eigen/config.py`) straight from the IMF, OECD and BIS
(no DBnomics, which has gone stale), and builds:

- a **quarterly panel** (country × quarter × indicator) of complete quarters, for fitting the
  eigen-economies / archetypes;
- a **live table**: the latest value of every indicator, carried forward until the next
  release, for projecting countries onto them between quarterly refits.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m eigen run          # fetch + build + analyse + archetypes (about 2 minutes)
```

Optional: `export FRED_API_KEY=...` (free key from fred.stlouisfed.org) adds a fallback for
10-year yields.

Other commands: `python -m eigen fetch`, `python -m eigen build`, `python -m eigen analyse`, `python -m eigen archetypes`,
`python -m eigen fetch --only cpi_core --refresh` (retry one indicator).

## Outputs (in `data/`)

| file | what |
|---|---|
| `panel/panel_quarterly.csv` | scaled, ready for PCA (slog on inflation and rates, CLI centred on 0) |
| `panel/panel_quarterly_raw.csv` | same, in natural units |
| `panel/provenance.csv` | which series filled each cell (`~est` = IMF current-year estimate, `[XM]` = euro-area figure) |
| `panel/live_table.csv` | latest value, period and age of every country × indicator |
| `panel/live_row.csv` | one scaled row per country to project onto the current fit |
| `coverage.md` | fetch results, freshness grid and completeness. **Read this after every run** |
| `tidy/observations.csv` | every observation, long format |
| `raw/…` | every download, timestamped and never overwritten, so data vintages build up for later point-in-time work |

## Analysis outputs (in `data/analysis/`)

A rolling PCA: one fit per quarter on the previous 20 quarters, pooled across countries. Settings
are in `ANALYSIS` in `eigen/config.py`; the method is described at the top of `eigen/analysis.py`.

| file | what |
|---|---|
| `summary.md` | latest fit: spectrum, each eigen-economy's strong ingredients, top and bottom countries now. **Start here** |
| `loadings.csv` | every fit's recipe: window × component × indicator |
| `spectrum.csv` | singular values, variance shares, and `degenerate_with_next` (pairs that may blur or swap) |
| `drift.csv` | per window and component: match with the previous window, angle vs a year ago and vs today |
| `drift_cross.csv` | cosine of each component with every *other* component a year earlier ("is 2 turning into 3?") |
| `trajectory_rolling.csv` | each country's weights at each quarter, on that quarter's own fit |
| `scores_latest_fit.csv` | each country's whole history on today's fit (comparable across time) |
| `live_scores.csv` | the live table projected onto today's fit, with how many indicators were missing |

## Archetype outputs (in `data/archetypes/`)

One fixed archetypal analysis over the whole history: a few corner types, with every
country-quarter a blend of them in percentages that add to 100%. Settings are in `ARCHETYPES` in
`eigen/config.py`; the method is described at the top of `eigen/archetypes.py`.

| file | what |
|---|---|
| `summary.md` | each archetype's profile (natural units and σ), which real country-quarters it is made of, and every country's mixture now. **Start here** |
| `elbow.csv` | variance explained for k = 2–8 archetypes, and which k was used |
| `profiles.csv` | archetype × indicator, as z-score and in natural units |
| `composition.csv` | the real country-quarters each archetype is a blend of |
| `weights.csv` | every country-quarter's mixture since 1995, plus `unusual` (how badly any mix fits) |
| `live_weights.csv` | the live table's mixtures today |

## Indicators and sources

| indicator | primary | fallback(s) |
|---|---|---|
| Real GDP growth (% y/y) | OECD quarterly national accounts | IMF WEO (annual) |
| OECD leading indicator | OECD CLI (monthly) | none |
| Unemployment rate | OECD monthly | OECD quarterly, IMF WEO |
| Headline CPI (% y/y) | OECD prices (COICOP 2018) | OECD prices (COICOP 1999), IMF WEO |
| Core CPI (% y/y) | OECD prices, ex food & energy | COICOP 1999 version |
| Policy rate | BIS (euro members use the ECB rate) | none |
| 10-year yield | OECD financial markets | FRED (with key) |
| Credit-to-GDP gap | BIS | none |
| Real house prices (% y/y) | BIS selected property prices | none |
| Current account (% GDP) | IMF WEO (annual) | none |
| Real effective exchange rate (% y/y) | BIS broad REER | none |
| Budget balance (% GDP) | IMF WEO (annual) | none |
| Stock market (log % y/y) | OECD share price index | none |

Fallbacks only fill gaps, quarter by quarter. Monthly data enters the panel only once all
three months of a quarter are in. Annual figures are held across their four quarters. WEO
projections (future years) are never used.

## When a series fails

Every series fetched on the first live run (5 Dec 2026). A failure doesn't stop the run: it shows as
`FAILED` in the console and in `coverage.md`, and observations from earlier runs stay in use. A
series that hit a transient error (network, 429, 5xx) and fell back to its last download shows as
`STALE`.

To fix an OECD key: find the dataset in [OECD Data Explorer](https://data-explorer.oecd.org),
select the filters, click **Developer API**, and copy the part of the URL after the dataflow
into `SERIES` in `eigen/config.py`. Leave the country position empty, because the pipeline
filters countries itself. Note the OECD allows about 60 downloads an hour, which is why each
series is fetched in one call and cached for 24 hours.

All settings (countries, indicators, sources, priorities, scaling) are in `eigen/config.py`.

## Expected gaps

- **Credit gap and house prices** lag by 2–3 quarters at the BIS.
- **Core CPI:** none for China, India, Brazil or Indonesia; Australia only from 2025.
- **OECD leading indicator:** none for the Netherlands or Switzerland.
- **10-year yield:** none for Türkiye; Indonesia stops at Dec 2024; Mexico is partial.
- **Japan policy rate:** the BIS has none for Apr 2013–Aug 2016 (monetary-base targeting).
- **India unemployment:** monthly only since 2025; earlier years come from WEO.

## Using it from Claude Code

The repo includes `CLAUDE.md` (project context) and a project skill at
`.claude/skills/eigen-data/`. In Claude Code, ask something like "refresh the economic data and
tell me what failed" and it will run the pipeline and summarise `coverage.md`.

- **On your machine** (`claude` in the terminal, or Local in the Desktop app): uses your own
  internet connection, so nothing extra is needed.
- **Cloud sessions** (claude.ai/code, the mobile app, `claude --cloud`): the default
  **Trusted** network setting allows PyPI but not the data sites. Edit the cloud environment and
  set network access to **Custom**, tick *Also include default list of common package managers*,
  and add:

  ```
  sdmx.oecd.org
  stats.bis.org
  www.imf.org
  api.stlouisfed.org
  ```

  Optional setup script, so dependencies are cached between sessions:

  ```bash
  pip install pandas numpy requests pytest
  ```

  For the FRED fallback, add your key as a network secret for `api.stlouisfed.org`, or as a
  `FRED_API_KEY` environment variable. Cloud sessions clone from GitHub, so push the repo there
  first.

## Tests

```bash
pytest -q
```
