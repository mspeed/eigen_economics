"""Archetypal analysis: every country-quarter as a percentage blend of a few corner types.

Cutler & Breiman (1994). With X the standardised panel (rows = country-quarters):

    X ≈ A Z,   Z = B X

  - Z (k x indicators): the archetypes, each a blend of real rows (rows of B are
    non-negative and sum to 1), so they sit on the edge of the data cloud.
  - A (rows x k): each row's mixture, non-negative and summing to 1 (percentages).

There is no closed-form solution. We alternate accelerated projected-gradient steps
on A and B with adaptive step sizes (as in Mørup & Hansen's 2012 PCHA), start each run from
FurthestSum (points far apart on the edge of the cloud), and keep the best of several
restarts. Everything is vectorised NumPy, no SciPy.

This is the **fixed** fit: one set of archetypes over the whole history, so a
country's percentages are comparable across decades. (The rolling PCA in
analysis.py tells the drift story.)

Rows are standardised over the whole history (pooled z-scores) and capped at ±3σ
(otherwise single crisis quarters each claim a corner), the few gaps are imputed
with the same low-rank method as the PCA, and rows missing more than
`max_missing_per_row` indicators are left out of the fit. Projection (any row, incl.
the live table) solves the same constrained least squares on observed indicators
only; the leftover error is reported as how *unusual* that row is.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .analysis import _impute, load_panel
from .config import ANALYSIS, ARCHETYPES, COUNTRIES, INDICATOR_NAMES, INDICATORS
from .panel import unscale


# ------------------------------------------------------------------------ core maths

def simplex_project(y: np.ndarray) -> np.ndarray:
    """Euclidean projection of each row onto the probability simplex (Duchi et al. 2008)."""
    k = y.shape[1]
    u = -np.sort(-y, axis=1)
    css = np.cumsum(u, axis=1) - 1
    cond = u - css / np.arange(1, k + 1) > 0
    rho = k - 1 - np.argmax(cond[:, ::-1], axis=1)  # last index where cond holds
    theta = css[np.arange(len(y)), rho] / (rho + 1)
    return np.maximum(y - theta[:, None], 0)


def _spectral_norm(m: np.ndarray) -> float:
    return float(np.linalg.norm(m, 2)) if m.size else 0.0


def _fista_A(x: np.ndarray, z: np.ndarray, a: np.ndarray, steps: int,
             mask: np.ndarray | None = None) -> np.ndarray:
    """Minimise ||mask * (x - a z)||² over rows of a on the simplex."""
    lip = 2 * _spectral_norm(z @ z.T) + 1e-12
    y, a_prev, t = a.copy(), a.copy(), 1.0
    for _ in range(steps):
        r = y @ z - x
        if mask is not None:
            r = r * mask
        a_new = simplex_project(y - (2 / lip) * (r @ z.T))
        t_new = (1 + np.sqrt(1 + 4 * t * t)) / 2
        y = a_new + ((t - 1) / t_new) * (a_new - a_prev)
        a_prev, t = a_new, t_new
    return a_prev


def furthest_sum(x: np.ndarray, k: int, rng: np.random.Generator) -> list[int]:
    """Mørup & Hansen's initialisation: greedily add the row furthest (in summed
    distance) from those already picked, starting from a random row; the random
    seed row is then swapped out, as in the original."""
    n = len(x)
    picked = [int(rng.integers(n))]
    dist = np.linalg.norm(x - x[picked[0]], axis=1)
    for _ in range(k):
        cand = int(np.argmax(np.where(np.isin(np.arange(n), picked), -np.inf, dist)))
        picked.append(cand)
        dist = dist + np.linalg.norm(x - x[cand], axis=1)
    return picked[1:]


@dataclass
class AAResult:
    z: np.ndarray  # k x p archetypes (standardised units)
    a: np.ndarray  # n x k mixtures
    b: np.ndarray  # k x n archetype composition
    sse: float
    explained: float  # 1 - SSE / total sum of squares


def _adaptive_steps(obj, grad, proj, w: np.ndarray, mu: float, lip: float, steps: int,
                    f: float) -> tuple[np.ndarray, float, float]:
    """Projected gradient with an adaptive step (as in PCHA): grow the step by 1.2
    after a success, halve it after a failure. Returns (w, mu, objective)."""
    for _ in range(steps):
        g = grad(w)
        for _ in range(30):
            w_new = proj(w - (mu / lip) * g)
            f_new = obj(w_new)
            if f_new <= f:
                w, f, mu = w_new, f_new, mu * 1.2
                break
            mu /= 2
        else:
            break
    return w, mu, f


def fit_aa(x: np.ndarray, k: int, restarts: int = 10, seed: int = 0, max_iter: int = 1000,
           inner: int = 5, tol: float = 1e-6) -> AAResult:
    """Best of `restarts` runs of alternating constrained least squares."""
    rng = np.random.default_rng(seed)
    n = len(x)
    sst = float(((x - x.mean(axis=0)) ** 2).sum())
    xxt_norm = _spectral_norm(x.T @ x)  # same non-zero spectrum as x x^T, much smaller
    best: AAResult | None = None
    for _ in range(restarts):
        b = np.zeros((k, n))
        b[np.arange(k), furthest_sum(x, k, rng)] = 1.0
        z = b @ x
        a = _fista_A(x, z, simplex_project(rng.random((n, k))), 20)
        sse = float(((x - a @ z) ** 2).sum())
        mu_a = mu_b = 1.0
        for _ in range(max_iter):
            prev = sse
            ata, atx = a.T @ a, a.T @ x
            b, mu_b, sse = _adaptive_steps(
                lambda bb: float(((x - a @ (bb @ x)) ** 2).sum()),
                lambda bb: 2 * (ata @ (bb @ x) - atx) @ x.T,
                simplex_project, b, mu_b, 2 * _spectral_norm(ata) * xxt_norm + 1e-12, inner, sse)
            z = b @ x
            zzt = z @ z.T
            a, mu_a, sse = _adaptive_steps(
                lambda aa: float(((x - aa @ z) ** 2).sum()),
                lambda aa: 2 * (aa @ z - x) @ z.T,
                simplex_project, a, mu_a, 2 * _spectral_norm(zzt) + 1e-12, inner, sse)
            if prev - sse < tol * sst:
                break
        if best is None or sse < best.sse:
            best = AAResult(z=z, a=a, b=b, sse=sse, explained=1 - sse / sst)
    # Order archetypes by how much of the data they account for (A1 = most common type).
    order = np.argsort(-best.a.sum(axis=0))
    return AAResult(best.z[order], best.a[:, order], best.b[order], best.sse, best.explained)


def elbow(ks: list[int], explained: list[float]) -> int:
    """Kneedle: the k whose point lies furthest above the chord from first to last."""
    k, e = np.asarray(ks, float), np.asarray(explained, float)
    if len(k) < 3:
        return int(k[-1])
    kn, en = (k - k[0]) / (k[-1] - k[0]), (e - e[0]) / max(e[-1] - e[0], 1e-12)
    return int(k[np.argmax(en - kn)])


def project_simplex(x: np.ndarray, z: np.ndarray, steps: int = 300) -> tuple[np.ndarray, np.ndarray]:
    """Mixture weights for rows of x (NaN = missing) and RMS residual per row,
    using only each row's observed indicators."""
    mask = ~np.isnan(x)
    x0 = np.where(mask, x, 0.0)
    a = np.full((len(x), len(z)), 1 / len(z))
    a = _fista_A(x0, z, a, steps, mask=mask.astype(float))
    resid = (x0 - a @ z) * mask
    rms = np.sqrt((resid ** 2).sum(axis=1) / np.maximum(mask.sum(axis=1), 1))
    return a, rms


# ------------------------------------------------------------------------ pipeline

@dataclass
class ArchetypeFit:
    k: int
    result: AAResult
    rows: pd.MultiIndex  # rows used in the fit
    mean: pd.Series
    std: pd.Series
    elbow: pd.DataFrame  # k, explained
    names: list[str]
    clip: float | None = None

    def project(self, df: pd.DataFrame, min_observed: int) -> pd.DataFrame:
        z = ((df[INDICATOR_NAMES] - self.mean) / self.std).to_numpy(dtype=float)
        if self.clip:
            z = np.clip(z, -self.clip, self.clip)  # NaNs pass through
        ok = (~np.isnan(z)).sum(axis=1) >= min_observed
        w = np.full((len(df), self.k), np.nan)
        rms = np.full(len(df), np.nan)
        if ok.any():
            w[ok], rms[ok] = project_simplex(z[ok], self.result.z)
        out = pd.DataFrame(w, index=df.index, columns=self.names)
        out["unusual"] = rms
        out["n_missing"] = np.isnan(z).sum(axis=1)
        return out


def fit_fixed(panel: pd.DataFrame, k: int | str | None = None) -> ArchetypeFit:
    cfg = ARCHETYPES
    max_missing = ANALYSIS["max_missing_per_row"]
    w = panel[panel.isna().sum(axis=1) <= max_missing]
    mean, std = w.mean(), w.std(ddof=1).replace(0, 1.0)
    x = _impute(((w - mean) / std).to_numpy(), ANALYSIS["n_components"])
    if cfg["clip_sigma"]:
        x = np.clip(x, -cfg["clip_sigma"], cfg["clip_sigma"])

    ks = list(range(cfg["k_min"], cfg["k_max"] + 1))
    scan = {kk: fit_aa(x, kk, restarts=cfg["restarts_scan"], seed=cfg["seed"]) for kk in ks}
    curve = pd.DataFrame({"k": ks, "explained": [scan[kk].explained for kk in ks]})
    k = k or cfg["n_archetypes"]
    if k == "auto":
        k = elbow(ks, curve["explained"].tolist())
    k = int(k)
    res = fit_aa(x, k, restarts=cfg["restarts_final"], seed=cfg["seed"] + 1)
    if k in scan and scan[k].sse < res.sse:
        res = scan[k]
    curve["chosen"] = curve["k"] == k
    return ArchetypeFit(k=k, result=res, rows=w.index, mean=mean, std=std, elbow=curve,
                        names=[f"A{i + 1}" for i in range(k)], clip=cfg["clip_sigma"])


def _tables(fit: ArchetypeFit, panel: pd.DataFrame, live_row: pd.DataFrame | None) -> dict[str, pd.DataFrame]:
    res = fit.result
    # Archetype profiles: standardised, and in natural units.
    zdf = pd.DataFrame(res.z, index=fit.names, columns=INDICATOR_NAMES)
    natural = zdf * fit.std + fit.mean
    for i in INDICATORS:
        natural[i.name] = unscale(natural[i.name], i.transform)
    profiles = (zdf.reset_index(names="archetype").melt("archetype", var_name="indicator", value_name="z")
                .merge(natural.reset_index(names="archetype").melt("archetype", var_name="indicator",
                                                                  value_name="value"),
                       on=["archetype", "indicator"]))

    # What each archetype is made of: the real rows with the most weight in B.
    comp = []
    for j, name in enumerate(fit.names):
        bj = pd.Series(res.b[j], index=fit.rows)
        for (c, q), wt in bj[bj > 0.01].sort_values(ascending=False).items():
            comp.append({"archetype": name, "country": c, "quarter": str(q), "weight": wt})

    min_obs = len(INDICATOR_NAMES) - ANALYSIS["max_missing_per_row"]
    weights = fit.project(panel, min_obs).reset_index()
    weights["quarter"] = weights["quarter"].astype(str)
    out = {"elbow": fit.elbow, "profiles": profiles, "composition": pd.DataFrame(comp),
           "weights": weights}
    if live_row is not None:
        out["live_weights"] = fit.project(live_row, min_obs).reset_index()
    return out


def summary_markdown(fit: ArchetypeFit, t: dict[str, pd.DataFrame]) -> str:
    name = {c: n for c, (_, n) in COUNTRIES.items()}
    labels = {i.name: i.label for i in INDICATORS}
    units = {i.name: i.units.replace("slog(", "").rstrip(")") for i in INDICATORS}
    units["cli"] = "index"
    q = fit.rows.get_level_values("quarter")
    lines = [
        f"# Archetypes — fixed fit, {q.min()}–{q.max()}", "",
        f"{fit.k} archetypes from {len(fit.rows)} country-quarters, explaining "
        f"{100 * fit.result.explained:.1f}% of the variance. Every country-quarter is a blend "
        f"of them with percentages that add to 100%. Fitted on z-scores capped at "
        f"±{fit.clip:g}σ, so profiles below are those of the capped data.", "",
        "## Choosing k", "", "| k | variance explained | |", "|---|---|---|",
    ]
    for r in fit.elbow.itertuples():
        lines.append(f"| {r.k} | {100 * r.explained:.1f}% | {'← chosen' if r.chosen else ''} |")
    lines.append("")

    prof = t["profiles"].set_index(["archetype", "indicator"])
    comp = t["composition"]
    live = t.get("live_weights")
    live = live.set_index("country") if live is not None else None
    for a in fit.names:
        lines += [f"## {a}", ""]
        p = prof.loc[a].sort_values("z")
        hi = p[p["z"] > 0.75][::-1]
        lo = p[p["z"] < -0.75]
        fmt = lambda s: ", ".join(f"{labels[i]} {r.value:.1f} {units[i]} ({r.z:+.1f}σ)" for i, r in s.iterrows())
        lines += [f"- **High:** {fmt(hi) or '—'}", f"- **Low:** {fmt(lo) or '—'}"]
        made = comp[comp["archetype"] == a].head(5)
        lines.append("- **Made of:** " + ", ".join(
            f"{name.get(r.country, r.country)} {r.quarter} ({100 * r.weight:.0f}%)" for r in made.itertuples()))
        if live is not None:
            s = live[a].dropna().sort_values(ascending=False)
            lines.append("- **Closest now:** " + ", ".join(f"{name[c]} {100 * v:.0f}%" for c, v in s[:4].items()))
        lines.append("")

    if live is not None:
        lines += ["## Mixtures now (live table)", "",
                  "| country | " + " | ".join(fit.names) + " | unusual |",
                  "|" + "---|" * (fit.k + 2)]
        for c, r in live.sort_values(fit.names[0], ascending=False).iterrows():
            cells = " | ".join(f"{100 * r[a]:.0f}%" if not np.isnan(r[a]) else "—" for a in fit.names)
            lines.append(f"| {name[c]} | {cells} | {r['unusual']:.2f} |")
        lines += ["", "`unusual` = RMS distance (in σ) from the nearest blend of archetypes; "
                      "high means no mix of the known types fits well.", ""]
    return "\n".join(lines)


def run(data_dir) -> Path:
    data_dir = Path(data_dir)
    panel = load_panel(data_dir)
    fit = fit_fixed(panel)
    live_path = data_dir / "panel" / "live_row.csv"
    live_row = pd.read_csv(live_path).set_index("country") if live_path.exists() else None
    if live_row is not None:
        live_row = live_row[live_row.index.isin(COUNTRIES)]
    tables = _tables(fit, panel, live_row)
    out = data_dir / "archetypes"
    out.mkdir(parents=True, exist_ok=True)
    for n, df in tables.items():
        df.to_csv(out / f"{n}.csv", index=False)
    (out / "summary.md").write_text(summary_markdown(fit, tables), encoding="utf-8")
    return out
