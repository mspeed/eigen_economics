"""Rolling PCA on a synthetic panel with a known factor structure."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from eigen import analysis
from eigen.config import ANALYSIS, COUNTRIES, INDICATOR_NAMES

P = len(INDICATOR_NAMES)
COUNTRY_IDS = list(COUNTRIES)


def make_panel(variances=(9.0, 4.0, 1.5), noise=0.3, quarters=60, seed=1, drift=0.0):
    """Rows = country-quarters driven by len(variances) latent factors.

    `drift` rotates the first two true loadings gradually over time.
    """
    rng = np.random.default_rng(seed)
    loadings, _ = np.linalg.qr(rng.normal(size=(P, len(variances))))
    qs = pd.period_range("2010Q1", periods=quarters, freq="Q")
    rows, idx = [], []
    for c in COUNTRY_IDS:
        level = rng.normal(size=len(variances)) * np.sqrt(variances)  # persistent "type"
        for t, q in enumerate(qs):
            f = 0.7 * level + 0.3 * rng.normal(size=len(variances)) * np.sqrt(variances)
            L = loadings.copy()
            if drift:
                a = drift * t / quarters
                L[:, 0], L[:, 1] = (np.cos(a) * loadings[:, 0] + np.sin(a) * loadings[:, 1],
                                    -np.sin(a) * loadings[:, 0] + np.cos(a) * loadings[:, 1])
            rows.append(L @ f + noise * rng.normal(size=P))
            idx.append((c, q))
    panel = pd.DataFrame(rows, columns=INDICATOR_NAMES,
                         index=pd.MultiIndex.from_tuples(idx, names=["country", "quarter"]))
    return panel, loadings


def subspace_cos(a, b):
    """Smallest cosine of the principal angles between two column spaces."""
    qa, _ = np.linalg.qr(a)
    qb, _ = np.linalg.qr(b)
    return np.linalg.svd(qa.T @ qb, compute_uv=False).min()


@pytest.fixture
def settings(monkeypatch):
    monkeypatch.setitem(ANALYSIS, "first_window_end", "2014Q4")
    monkeypatch.setitem(ANALYSIS, "n_components", 3)
    monkeypatch.setitem(ANALYSIS, "window_quarters", 20)
    return ANALYSIS


def test_fit_recovers_factor_space(settings):
    panel, true = make_panel()
    end = panel.index.get_level_values("quarter").max()
    f = analysis.fit_window(panel, end)
    # z-scoring rescales columns a little, so compare spaces after undoing it
    est = f.loadings.to_numpy() * f.std.to_numpy()[:, None]
    assert subspace_cos(est, true) > 0.97
    assert f.variance_share()[:3].sum() > 0.75
    assert np.allclose(f.loadings.T @ f.loadings, np.eye(3), atol=1e-8)


def test_align_undoes_permutation_and_sign():
    rng = np.random.default_rng(0)
    v, _ = np.linalg.qr(rng.normal(size=(P, 4)))
    shuffled = v[:, [2, 0, 3, 1]] * np.array([1, -1, -1, 1])
    order, signs, match = analysis._align(v, shuffled, 4)
    assert np.allclose(shuffled[:, order] * signs, v)
    assert np.allclose(match, 1)


def test_rolling_tracks_components_through_drift(settings):
    panel, _ = make_panel(drift=0.6)
    fits = analysis.rolling(panel)
    assert len(fits) == panel.index.get_level_values("quarter").nunique() - 19  # one per quarter
    latest = fits[-1]
    assert list(latest.rank) == [1, 2, 3]  # labels follow today's variance order
    v = latest.loadings.to_numpy()
    assert (v[np.abs(v).argmax(axis=0), range(3)] > 0).all()  # biggest loading positive today
    # successive windows overlap by 19/20 quarters, so the strong components barely move
    matches = np.array([f.match[:2] for f in fits[1:]])
    assert matches.min() > 0.9


def test_missing_cells_are_imputed_and_projection_skips_gaps(settings):
    panel, true = make_panel()
    rng = np.random.default_rng(5)
    holed = panel.mask(rng.random(panel.shape) < 0.05)
    end = panel.index.get_level_values("quarter").max()
    full = analysis.fit_window(panel, end)
    f = analysis.fit_window(holed, end)
    assert f.n_imputed > 0
    assert subspace_cos(f.loadings.to_numpy(), full.loadings.to_numpy()) > 0.97

    rows = panel.xs(end, level="quarter", drop_level=False)
    base = analysis.project(full, rows)
    one_gap = rows.copy()
    one_gap.iloc[:, 0] = np.nan
    gapped = analysis.project(full, one_gap)
    assert (gapped["n_missing"] == 1).all()
    assert np.corrcoef(base["PC1"], gapped["PC1"])[0, 1] > 0.98
    too_many = rows.copy()
    too_many.iloc[:, :6] = np.nan
    assert analysis.project(full, too_many)[["PC1", "PC2", "PC3"]].isna().all().all()


def test_projection_of_complete_rows_matches_fit_scores(settings):
    panel, _ = make_panel()
    end = panel.index.get_level_values("quarter").max()
    f = analysis.fit_window(panel, end)
    p = analysis.project(f, panel.loc[f.scores.index])
    r = [np.corrcoef(p[c], f.scores[c])[0, 1] for c in f.loadings.columns]
    assert min(r) > 0.999


def test_close_eigenvalues_are_flagged_as_blurred():
    # 360 rows / 4 quarters per independent obs -> N_eff = 90, error ~ 15% of each eigenvalue
    sv = np.sqrt(np.array([100.0, 50.0, 48.0, 10.0]) * 359)
    f = analysis.Fit(end=None, mean=None, std=None, loadings=pd.DataFrame(np.zeros((P, 3))),
                     singular_values=sv, scores=None, n_imputed=0, n_rows=360,
                     match=np.full(3, np.nan), rank=np.arange(1, 4))
    assert list(f.degenerate_with_next(4)) == [False, True, False, False]
    assert not f.degenerate_with_next(0.01)[1]  # with far more data the gap is significant


def test_run_writes_outputs(settings, tmp_path):
    panel, _ = make_panel()
    out = tmp_path / "panel"
    out.mkdir()
    flat = panel.reset_index()
    flat["quarter"] = flat["quarter"].astype(str)
    flat.to_csv(out / "panel_quarterly.csv", index=False)
    last = panel.xs(panel.index.get_level_values("quarter").max(), level="quarter")
    last.reset_index().to_csv(out / "live_row.csv", index=False)

    res = analysis.run(tmp_path)
    for name in ["spectrum", "loadings", "drift", "drift_cross", "trajectory_rolling",
                 "scores_latest_fit", "live_scores"]:
        assert (res / f"{name}.csv").exists(), name
    md = (res / "summary.md").read_text()
    assert "## PC1" in md and "## PC3" in md
    live = pd.read_csv(res / "live_scores.csv")
    assert len(live) == len(COUNTRY_IDS) and live["PC1"].notna().all()
