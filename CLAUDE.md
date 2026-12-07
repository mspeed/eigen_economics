# Eigen-economies

Matt's project to describe the world's largest economies (18 for now; Russia and Saudi Arabia are
parked in `DROPPED_COUNTRIES`) as mixtures of a few characteristic
"eigen-economies" (PCA, and archetypal analysis as an alternative), tracked over time, eventually
with a public website.

## Layout

- `eigen/`: data pipeline (`python -m eigen run`). Use the `eigen-data` skill to run or debug it.
  - `config.py`: countries, the 13 indicators, sources and keys. Edit settings here, not elsewhere.
  - `sources.py` / `sdmx.py`: fetch and parse OECD, BIS, IMF DataMapper and FRED.
  - `panel.py`: quarterly panel, priority-based gap filling with provenance, and the live table.
  - `analysis.py`: rolling PCA (`python -m eigen analyse`): eigen-economy recipes, drift, blur flags, country weights.
  - `archetypes.py`: fixed archetypal analysis (`python -m eigen archetypes`): corner types and % mixtures.
- `tests/`: offline tests that use a fake HTTP session. Run `pytest -q` after any change.
- `legacy/`: the 2023 SVD sketch (10 countries × 7 unlabelled columns). Reference only.
- `data/`: generated and git-ignored. `data/raw/` is an append-only archive of every download, so never delete it.

## Design decisions to keep

- The panel is quarterly and holds **complete quarters only**. Monthly data only enters once all three months are in. Annual figures are held across their four quarters.
- **Refit quarterly on the clean panel. Project the live table (carried-forward latest values) as often as you like.** Never refit on carried-forward rows.
- Inflation, policy rates and yields get `slog` scaling (sign · log1p|x|), so Türkiye-style extremes don't dominate.
- IMF WEO projections (future years) are never used. Current-year WEO values are flagged `~est`.
- Fetch straight from the original sources. DBnomics mirrors went stale in 2025–26.
- PCA is **pooled across countries, in levels** (not each country against its own normal), because the goal is "what kind of economy is this", not "how unusual is this quarter for it". So unemployment stays a level, and there is no separate real policy rate (it is implied by the policy rate and inflation columns).
- Each fit z-scores within its 20-quarter window, imputes the few gaps by iterative low-rank SVD, and drops rows missing more than 4 of 13 indicators. Projection uses the probabilistic-PCA posterior mean, so a missing indicator shrinks a weight towards 0 instead of inflating it.
- Components are aligned window to window (order and sign), then the whole history is relabelled so PC1..PC5 are today's components in variance order, with each one's biggest loading today positive. Near-equal singular values are flagged with North's rule (N_eff = rows / 4).
- Archetypal analysis is the public layer: **one fixed fit over the whole history** (1995–now), so a country's percentages are comparable across decades; the rolling PCA tells the drift story. Rolling archetypes and "archetypal times" are possible later additions.
- Archetypes are fitted on pooled z-scores **capped at ±3σ** (uncapped, single crisis quarters like Indonesia 1998 each claim a corner), with **k = 5** (the elbow says 4, but the 5th corner is the distinct credit-boom type). Fitting is alternating projected gradient on the simplex with adaptive steps, FurthestSum starts, best of 20 restarts, fixed seed.
