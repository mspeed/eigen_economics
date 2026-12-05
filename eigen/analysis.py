"""Eigen-economies: rolling PCA on the quarterly panel.

For each window end t (one per quarter), take the last `window_quarters` quarters of the
clean panel, pooled across countries:

  1. standardise each indicator within the window (z-scores, pooled, not per country);
  2. fill the few missing cells by iterative low-rank (EM) imputation, dropping rows with
     more than `max_missing_per_row` gaps;
  3. SVD of the window matrix: V = eigen-economy recipes (loadings), singular values =
     how much each explains;
  4. line the components up with the previous window (order and sign can flip between
     fits) so that "PC2" means the same thing over time;
  5. flag near-degenerate pairs (North's rule of thumb): when two singular values are
     within sampling error of each other, those components blur into each other.

Countries are then projected onto each fit: missing indicators are skipped by solving
least squares on the observed ones, so a country with a gap still gets weights.

The live table (carried-forward latest values) is only ever projected, never fitted.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ANALYSIS, COUNTRIES, INDICATOR_NAMES, INDICATORS


@dataclass
class Fit:
    end: pd.Period
    mean: pd.Series  # per indicator, in scaled panel units
    std: pd.Series
    loadings: pd.DataFrame  # indicators x PC1..PCk (unit vectors)
    singular_values: np.ndarray  # all of them, not just k
    scores: pd.DataFrame  # (country, quarter) x PC1..PCk, rows used in the fit
    n_imputed: int
    n_rows: int
    match: np.ndarray  # |cos| with the matched component of the previous window (nan for first)
    rank: np.ndarray  # which variance rank each tracked component had in this window (1-based)

    @property
    def k(self) -> int:
        return self.loadings.shape[1]

    def variance_share(self) -> np.ndarray:
        ev = self.singular_values ** 2
        return ev / ev.sum()

    def degenerate_with_next(self, autocorr_quarters: float) -> np.ndarray:
        """North et al. (1982): eigenvalue sampling error ~ lambda * sqrt(2 / N_eff).

        N_eff is the row count divided by `autocorr_quarters`, because successive
        quarters of one country are far from independent. Returns, per variance rank,
        whether that eigenvalue is within error of the next one.
        """
        lam = self.singular_values ** 2
        n_eff = max(self.n_rows / autocorr_quarters, 2)
        err = lam * np.sqrt(2 / n_eff)
        return np.append(lam[:-1] - lam[1:] < err[:-1], False)


def load_panel(data_dir) -> pd.DataFrame:
    p = Path(data_dir) / "panel" / "panel_quarterly.csv"
    if not p.exists():
        raise SystemExit(f"{p} not found — run `python -m eigen build` first.")
    df = pd.read_csv(p)
    df["quarter"] = pd.PeriodIndex(df["quarter"], freq="Q")
    df = df[df["country"].isin(COUNTRIES)]
    return df.set_index(["country", "quarter"])[INDICATOR_NAMES].astype(float).sort_index()


def _impute(z: np.ndarray, k: int, iters: int = 500, tol: float = 1e-8) -> np.ndarray:
    """Fill NaNs by alternating rank-k SVD reconstruction (centring each pass)."""
    miss = np.isnan(z)
    x = np.where(miss, 0.0, z)
    if not miss.any():
        return x
    for _ in range(iters):
        mu = x.mean(axis=0)
        u, s, vt = np.linalg.svd(x - mu, full_matrices=False)
        rec = (u[:, :k] * s[:k]) @ vt[:k] + mu
        delta = np.mean((x[miss] - rec[miss]) ** 2)
        x[miss] = rec[miss]
        if delta < tol:
            break
    return x


def _align(prev: np.ndarray, cur: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reorder and re-sign the top-k columns of `cur` to best match `prev` (both p x k).

    Returns (order, signs, |cos| per matched pair). Exhaustive over permutations,
    which is cheap for the handful of components we track.
    """
    c = prev.T @ cur[:, :k]  # k x k cosines (unit vectors)
    best, best_perm = -1.0, None
    for perm in permutations(range(k)):
        score = sum(abs(c[i, perm[i]]) for i in range(k))
        if score > best:
            best, best_perm = score, perm
    order = np.array(best_perm)
    signs = np.sign([c[i, order[i]] for i in range(k)])
    signs[signs == 0] = 1
    return order, signs, np.abs([c[i, order[i]] for i in range(k)])


def fit_window(panel: pd.DataFrame, end: pd.Period, prev: Fit | None = None,
               window: int | None = None, k: int | None = None,
               max_missing: int | None = None) -> Fit | None:
    window = window or ANALYSIS["window_quarters"]
    k = k or ANALYSIS["n_components"]
    max_missing = ANALYSIS["max_missing_per_row"] if max_missing is None else max_missing

    q = panel.index.get_level_values("quarter")
    w = panel[(q > end - window) & (q <= end)]
    w = w[w.isna().sum(axis=1) <= max_missing]
    if len(w) < max(3 * len(INDICATOR_NAMES), 2 * k) or w.notna().sum().min() < 5:
        return None

    mean, std = w.mean(), w.std(ddof=1).replace(0, 1.0)
    z = ((w - mean) / std).to_numpy()
    n_imputed = int(np.isnan(z).sum())
    x = _impute(z, k)
    x = x - x.mean(axis=0)
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    v = vt.T

    if prev is None:
        # First window: make each component's biggest loading positive.
        order = np.arange(k)
        signs = np.sign(v[np.abs(v[:, :k]).argmax(axis=0), np.arange(k)])
        match = np.full(k, np.nan)
    else:
        order, signs, match = _align(prev.loadings.to_numpy(), v, k)
    v_k = v[:, order] * signs
    scores = (u[:, order] * s[order]) * signs

    cols = [f"PC{i + 1}" for i in range(k)]
    return Fit(
        end=end, mean=mean, std=std,
        loadings=pd.DataFrame(v_k, index=INDICATOR_NAMES, columns=cols),
        singular_values=s,
        scores=pd.DataFrame(scores, index=w.index, columns=cols),
        n_imputed=n_imputed, n_rows=len(w), match=match, rank=order + 1,
    )


def project(fit: Fit, rows: pd.DataFrame, min_observed: int | None = None) -> pd.DataFrame:
    """Weights of each row on the fit's components, using only its observed indicators.

    This is the probabilistic-PCA posterior mean: least squares on the observed
    indicators, shrunk towards 0 along directions those indicators barely pin down
    (e.g. a country with no CLI on a CLI-heavy component). With nothing missing it
    is very close to the plain projection z @ V.
    """
    min_observed = min_observed or max(fit.k + 2, len(INDICATOR_NAMES) - ANALYSIS["max_missing_per_row"])
    z = ((rows[INDICATOR_NAMES] - fit.mean) / fit.std).to_numpy(dtype=float)
    v = fit.loadings.to_numpy()
    lam = fit.singular_values ** 2 / max(fit.n_rows - 1, 1)  # eigenvalues
    kept = lam[fit.rank - 1]
    noise = lam[fit.k:].mean() if len(lam) > fit.k else 1e-6  # residual variance per indicator
    prior = np.diag(noise / kept)
    out = np.full((len(rows), fit.k), np.nan)
    n_obs = (~np.isnan(z)).sum(axis=1)
    for i, row in enumerate(z):
        obs = ~np.isnan(row)
        if obs.sum() >= min_observed:
            vo = v[obs]
            out[i] = np.linalg.solve(vo.T @ vo + prior, vo.T @ row[obs])
    res = pd.DataFrame(out, index=rows.index, columns=fit.loadings.columns)
    res["n_missing"] = len(INDICATOR_NAMES) - n_obs
    return res


def _relabel(f: Fit, order: np.ndarray, signs: np.ndarray) -> None:
    cols = list(f.loadings.columns)
    f.loadings = pd.DataFrame(f.loadings.to_numpy()[:, order] * signs, index=f.loadings.index, columns=cols)
    f.scores = pd.DataFrame(f.scores.to_numpy()[:, order] * signs, index=f.scores.index, columns=cols)
    f.match, f.rank = f.match[order], f.rank[order]


def rolling(panel: pd.DataFrame, **kw) -> list[Fit]:
    """Fit every window, chaining the alignment, then relabel the whole history so that
    PC1..PCk are the latest fit's components in variance order, each signed so that its
    biggest loading today is positive. Identity and sign stay continuous through time."""
    quarters = panel.index.get_level_values("quarter").unique().sort_values()
    first_end = pd.Period(ANALYSIS["first_window_end"], freq="Q")
    fits, prev = [], None
    for end in quarters[quarters >= first_end]:
        f = fit_window(panel, end, prev=prev, **kw)
        if f is not None:
            fits.append(f)
            prev = f
    if fits:
        latest = fits[-1]
        order = np.argsort(latest.rank)
        v = latest.loadings.to_numpy()[:, order]
        signs = np.sign(v[np.abs(v).argmax(axis=0), np.arange(v.shape[1])])
        for f in fits:
            _relabel(f, order, signs)
    return fits


# ---------------------------------------------------------------------------- outputs

def _tables(fits: list[Fit], panel: pd.DataFrame, live_row: pd.DataFrame | None) -> dict[str, pd.DataFrame]:
    ac = ANALYSIS["autocorr_quarters"]
    latest = fits[-1]
    spectrum, loadings, drift, cross, traj = [], [], [], [], []
    by_end = {f.end: f for f in fits}
    for f in fits:
        share = f.variance_share()
        degen = f.degenerate_with_next(ac)
        for i in range(len(share)):
            spectrum.append({"window_end": str(f.end), "rank": i + 1,
                             "singular_value": f.singular_values[i], "variance_share": share[i],
                             "cumulative": share[: i + 1].sum(), "degenerate_with_next": bool(degen[i]),
                             "n_rows": f.n_rows, "n_imputed": f.n_imputed})
        lv = f.loadings.reset_index(names="indicator").melt("indicator", var_name="component",
                                                            value_name="loading")
        loadings.append(lv.assign(window_end=str(f.end)))
        year_ago = by_end.get(f.end - 4)
        for j, comp in enumerate(f.loadings.columns):
            r = int(f.rank[j])
            drift.append({
                "window_end": str(f.end), "component": comp, "variance_rank": r,
                "variance_share": share[r - 1],
                "match_prev": f.match[j],
                "angle_vs_year_ago_deg": _angle(f.loadings[comp], year_ago.loadings[comp]) if year_ago else np.nan,
                "angle_vs_latest_deg": _angle(f.loadings[comp], latest.loadings[comp]),
                "blurred": bool(degen[r - 1] or (r > 1 and degen[r - 2])),
            })
            if year_ago is not None:
                for comp2 in f.loadings.columns:
                    if comp2 != comp:
                        cross.append({"window_end": str(f.end), "component": comp,
                                      "vs_year_ago_component": comp2,
                                      "cosine": float(f.loadings[comp] @ year_ago.loadings[comp2])})
        # Rolling trajectory: each country at the window's last quarter, on that window's fit.
        at_end = panel[panel.index.get_level_values("quarter") == f.end]
        traj.append(project(f, at_end).reset_index())

    fixed = project(latest, panel).reset_index()
    out = {
        "spectrum": pd.DataFrame(spectrum),
        "loadings": pd.concat(loadings, ignore_index=True)[["window_end", "component", "indicator", "loading"]],
        "drift": pd.DataFrame(drift),
        "drift_cross": pd.DataFrame(cross),
        "trajectory_rolling": pd.concat(traj, ignore_index=True),
        "scores_latest_fit": fixed,
    }
    if live_row is not None:
        out["live_scores"] = project(latest, live_row).reset_index()
    for df in out.values():
        if "quarter" in df:
            df["quarter"] = df["quarter"].astype(str)
    return out


def _angle(a: pd.Series, b: pd.Series) -> float:
    return float(np.degrees(np.arccos(np.clip(abs(a @ b), 0, 1))))


def summary_markdown(fits: list[Fit], tables: dict[str, pd.DataFrame]) -> str:
    f = fits[-1]
    ac = ANALYSIS["autocorr_quarters"]
    share, degen = f.variance_share(), f.degenerate_with_next(ac)
    labels = {i.name: i.label for i in INDICATORS}
    window_start = f.end - ANALYSIS["window_quarters"] + 1
    lines = [
        f"# Eigen-economies — fit for {window_start}–{f.end}", "",
        f"{f.n_rows} country-quarters, {len(fits)} rolling fits since {fits[0].end}. "
        f"{f.n_imputed} of {f.n_rows * len(INDICATOR_NAMES)} cells imputed "
        f"({100 * f.n_imputed / (f.n_rows * len(INDICATOR_NAMES)):.1f}%).", "",
        "## Spectrum", "",
        "`≈` = within sampling error of the next one (North's rule), so the pair can blur or swap.", "",
        "| rank | variance | cumulative | |", "|---|---|---|---|",
    ]
    for i in range(len(share)):
        lines.append(f"| {i + 1} | {100 * share[i]:.1f}% | {100 * share[: i + 1].sum():.1f}% | "
                     f"{'≈ next' if degen[i] else ''} |")
    lines.append("")

    live = tables.get("live_scores")
    live = live.set_index("country") if live is not None else None
    drift = tables["drift"]
    drift = drift[drift["window_end"] == str(f.end)].set_index("component")
    fair = 1 / len(INDICATOR_NAMES)
    for comp in f.loadings.columns:
        ld = f.loadings[comp].sort_values()
        strong = ld[ld ** 2 > fair]
        d = drift.loc[comp]
        lines += [f"## {comp} — {100 * d['variance_share']:.1f}% of variance"
                  + (" (blurred with a neighbour)" if d["blurred"] else ""), ""]
        pos = ", ".join(f"{labels[i]} ({v:+.2f})" for i, v in strong[::-1].items() if v > 0)
        neg = ", ".join(f"{labels[i]} ({v:+.2f})" for i, v in strong.items() if v < 0)
        lines += [f"- **High end:** {pos or '—'}", f"- **Low end:** {neg or '—'}"]
        if live is not None:
            s = live[comp].dropna().sort_values()
            name = {c: n for c, (_, n) in COUNTRIES.items()}
            lines.append("- **Now, highest:** " + ", ".join(f"{name[c]} ({v:+.1f})" for c, v in s[::-1][:3].items()))
            lines.append("- **Now, lowest:** " + ", ".join(f"{name[c]} ({v:+.1f})" for c, v in s[:3].items()))
        if not np.isnan(d["angle_vs_year_ago_deg"]):
            lines.append(f"- Recipe moved {d['angle_vs_year_ago_deg']:.0f}° since the fit a year ago.")
        lines.append("")
    return "\n".join(lines)


def run(data_dir) -> Path:
    data_dir = Path(data_dir)
    panel = load_panel(data_dir)
    fits = rolling(panel)
    if not fits:
        raise SystemExit("Not enough data for a single window.")
    live_path = data_dir / "panel" / "live_row.csv"
    live_row = pd.read_csv(live_path).set_index("country") if live_path.exists() else None
    if live_row is not None:
        live_row = live_row[live_row.index.isin(COUNTRIES)]
    tables = _tables(fits, panel, live_row)
    out = data_dir / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(out / f"{name}.csv", index=False)
    (out / "summary.md").write_text(summary_markdown(fits, tables), encoding="utf-8")
    return out
