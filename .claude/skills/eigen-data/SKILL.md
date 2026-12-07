---
name: eigen-data
description: Fetch or refresh the eigen-economies macro dataset (13 indicators, 20 economies, from IMF/OECD/BIS) and build the quarterly panel and live table. Use when asked to update, refresh, rebuild, check or debug the economic data, or when panel files in data/panel/ are missing or stale.
allowed-tools: Bash(python -m eigen *) Bash(pip install -r requirements.txt) Bash(pytest *)
---

# Eigen-economies data pipeline

Run from the repository root.

1. If imports fail, run `pip install -r requirements.txt`.
2. Run `python -m eigen run`. This fetches every series (cached for 24 hours), builds the panel, runs the rolling PCA and the archetypal analysis (`python -m eigen analyse` / `python -m eigen archetypes` rerun just those).
   - Add `--refresh` to ignore the cache. The OECD allows about 60 downloads an hour, so don't refresh repeatedly.
   - Use `python -m eigen fetch --only <series_id or indicator> --refresh` to retry a single series.
3. Read `data/coverage.md` and report back:
   - any `FAILED` series and the error;
   - countries or indicators that are missing or more than 2 quarters stale;
   - where fallbacks (`*`) were used;
   - any `STALE` series (an old download was reused after a transient error).
4. If asked about the eigen-economies themselves, read `data/analysis/summary.md` (PCA) and `data/archetypes/summary.md` (archetypes and % mixtures).

## If every request fails with connection or proxy errors

The session has no route to the data hosts. In a Claude Code cloud session, the environment's
network access must be **Custom**, with these domains added and "Also include default list of
common package managers" ticked:

```
sdmx.oecd.org
stats.bis.org
www.imf.org
api.stlouisfed.org
```

**Full** access also works. Tell the user this rather than retrying.

## If one series fails with HTTP 400 or 404

Its SDMX key in `eigen/config.py` is probably wrong or out of date. For OECD series, the dimension
order is listed in the dataflow's structure:
`https://sdmx.oecd.org/public/rest/dataflow/<agency>/<DSD@DF>/latest?references=datastructure`.
Fix the key, re-fetch only that series, and run `pytest -q` before finishing.

## Outputs

- `data/panel/panel_quarterly.csv`: complete quarters, scaled for PCA. Fit on this.
- `data/panel/live_row.csv`: latest values carried forward. Project onto the fit with this.
- `data/panel/provenance.csv`: source of every cell.
- `data/panel/live_table.csv`: latest value, period and age per country × indicator.
- `data/analysis/`: rolling PCA outputs; `summary.md` first.
- `data/archetypes/`: archetype profiles and every country's % mixture; `summary.md` first.

Settings (countries, indicators, sources, priorities, scaling) live in `eigen/config.py`.
