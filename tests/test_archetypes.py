"""Archetypal analysis on data with planted corners."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from eigen import archetypes as ar
from eigen.config import ARCHETYPES, COUNTRIES, INDICATOR_NAMES

P = len(INDICATOR_NAMES)


def planted(k=4, n=600, noise=0.02, seed=0):
    """Rows are Dirichlet blends of k well-separated corners, plus a few pure rows."""
    rng = np.random.default_rng(seed)
    corners = 3 * rng.normal(size=(k, P))
    w = rng.dirichlet(np.full(k, 0.4), size=n)
    w[:k] = np.eye(k)  # make sure every corner is actually observed
    x = w @ corners + noise * rng.normal(size=(n, P))
    return x, corners, w


def match_corners(found, true):
    """Max over true corners of the distance to the nearest found corner (relative)."""
    d = np.linalg.norm(true[:, None, :] - found[None, :, :], axis=2)
    return d.min(axis=1).max() / np.linalg.norm(true, axis=1).mean()


def test_simplex_projection():
    y = np.array([[0.2, 0.3, 0.5], [2.0, 0.0, 0.0], [-1.0, -1.0, 5.0], [0.5, 0.5, 0.5]])
    p = ar.simplex_project(y)
    assert np.allclose(p.sum(axis=1), 1) and (p >= 0).all()
    assert np.allclose(p[0], y[0])  # already on the simplex
    assert np.allclose(p[1], [1, 0, 0]) and np.allclose(p[2], [0, 0, 1])
    assert np.allclose(p[3], [1 / 3] * 3)


def test_recovers_planted_archetypes():
    x, corners, w = planted()
    r = ar.fit_aa(x, 4, restarts=5)
    assert r.explained > 0.99
    assert match_corners(r.z, corners) < 0.05
    assert np.allclose(r.a.sum(axis=1), 1) and (r.a >= -1e-12).all()
    assert np.allclose(r.b.sum(axis=1), 1) and (r.b >= -1e-12).all()
    # archetypes are ordered by how much of the data they account for
    assert (np.diff(r.a.sum(axis=0)) <= 1e-9).all()


def test_elbow_finds_planted_k():
    x, _, _ = planted(k=4)
    ks = list(range(2, 8))
    ex = [ar.fit_aa(x, k, restarts=3).explained for k in ks]
    assert ar.elbow(ks, ex) == 4


def test_same_seed_same_answer():
    x, _, _ = planted()
    r1, r2 = ar.fit_aa(x, 4, restarts=3, seed=7), ar.fit_aa(x, 4, restarts=3, seed=7)
    assert np.allclose(r1.z, r2.z)


def test_projection_handles_gaps_and_flags_outliers():
    x, corners, w = planted(noise=0.0)
    rows = x[10:40].copy()
    a, rms = ar.project_simplex(rows, corners)
    assert np.abs(a - w[10:40]).max() < 1e-2 and rms.max() < 1e-2
    gappy = rows.copy()
    gappy[:, [0, 5]] = np.nan
    a2, _ = ar.project_simplex(gappy, corners)
    assert np.abs(a2 - w[10:40]).max() < 0.05
    far = (corners.mean(axis=0) + 10 * corners[0])[None, :]
    assert ar.project_simplex(far, corners)[1][0] > 5  # nothing in the hull fits it


@pytest.fixture
def small(monkeypatch):
    for key, val in {"k_min": 2, "k_max": 4, "restarts_scan": 2, "restarts_final": 3,
                     "n_archetypes": 3, "clip_sigma": 3.0}.items():
        monkeypatch.setitem(ARCHETYPES, key, val)


def test_run_writes_outputs(small, tmp_path):
    from test_analysis import make_panel
    panel, _ = make_panel()
    panel.iloc[::7, 2] = np.nan  # some gaps
    out = tmp_path / "panel"
    out.mkdir()
    flat = panel.reset_index()
    flat["quarter"] = flat["quarter"].astype(str)
    flat.to_csv(out / "panel_quarterly.csv", index=False)
    last = panel.xs(panel.index.get_level_values("quarter").max(), level="quarter")
    last.reset_index().to_csv(out / "live_row.csv", index=False)

    res = ar.run(tmp_path)
    for name in ["elbow", "profiles", "composition", "weights", "live_weights"]:
        assert (res / f"{name}.csv").exists(), name
    weights = pd.read_csv(res / "weights.csv")
    assert np.allclose(weights[["A1", "A2", "A3"]].sum(axis=1), 1)
    live = pd.read_csv(res / "live_weights.csv")
    assert len(live) == len(COUNTRIES) and live["unusual"].notna().all()
    elbow = pd.read_csv(res / "elbow.csv")
    assert list(elbow["k"]) == [2, 3, 4] and elbow["chosen"].sum() == 1
    md = (res / "summary.md").read_text()
    assert "## A3" in md and "Mixtures now" in md
