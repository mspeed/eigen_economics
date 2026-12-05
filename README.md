# Eigen-economies: data pipeline

Pulls 13 macro indicators for the 20 largest economies straight from the IMF, OECD and BIS
(no DBnomics, which has gone stale), and builds:

- a **quarterly panel** (country × quarter × indicator) of complete quarters, for fitting the
  eigen-economies / archetypes;
- a **live table**: the latest value of every indicator, carried forward until the next
  release, for projecting countries onto them between quarterly refits.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m eigen run          # fetch + build (~20 API calls, a few minutes)
```

Optional: `export FRED_API_KEY=...` (free key from fred.stlouisfed.org) adds a fallback for
10-year yields.

Other commands: `python -m eigen fetch`, `python -m eigen build`,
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

The pipeline was tested offline against simulated responses, not the live APIs, so a few keys
may need adjusting on the first run. A failure doesn't stop the run: it shows as `FAILED` in the
console and in `coverage.md`.

To fix an OECD key: find the dataset in [OECD Data Explorer](https://data-explorer.oecd.org),
select the filters, click **Developer API**, and copy the part of the URL after the dataflow
into `SERIES` in `eigen/config.py`. Leave the country position empty, because the pipeline
filters countries itself. Note the OECD allows about 60 downloads an hour, which is why each
series is fetched in one call and cached for 24 hours.

All settings (countries, indicators, sources, priorities, scaling) are in `eigen/config.py`.

## Expected gaps

- **Saudi Arabia, Russia:** thin OECD coverage, so expect WEO annual fallbacks and no CLI, core
  CPI, 10-year yield or equity series.
- **Credit gap and house prices** lag by about 2 quarters at the BIS.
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
