# Eigen-economies

Matt's project to describe the world's 20 largest economies as mixtures of a few characteristic
"eigen-economies" (PCA, and archetypal analysis as an alternative), tracked over time, eventually
with a public website.

## Layout

- `eigen/`: data pipeline (`python -m eigen run`). Use the `eigen-data` skill to run or debug it.
  - `config.py`: countries, the 13 indicators, sources and keys. Edit settings here, not elsewhere.
  - `sources.py` / `sdmx.py`: fetch and parse OECD, BIS, IMF DataMapper and FRED.
  - `panel.py`: quarterly panel, priority-based gap filling with provenance, and the live table.
- `tests/`: offline tests that use a fake HTTP session. Run `pytest -q` after any change.
- `data/`: generated and git-ignored. `data/raw/` is an append-only archive of every download, so never delete it.

## Design decisions to keep

- The panel is quarterly and holds **complete quarters only**. Monthly data only enters once all three months are in. Annual figures are held across their four quarters.
- **Refit quarterly on the clean panel. Project the live table (carried-forward latest values) as often as you like.** Never refit on carried-forward rows.
- Inflation, policy rates and yields get `slog` scaling (sign · log1p|x|), so Türkiye-style extremes don't dominate.
- IMF WEO projections (future years) are never used. Current-year WEO values are flagged `~est`.
- Fetch straight from the original sources. DBnomics mirrors went stale in 2025–26.
