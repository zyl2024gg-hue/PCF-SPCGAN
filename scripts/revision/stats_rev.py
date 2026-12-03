"""Rigorous statistical analysis utilities (Reviewer 2 Major #10).

Implements:
  - Exact paired sign-flip permutation test (exact 2^n for n<=14; Monte Carlo otherwise)
  - Exact Wilcoxon signed-rank test
  - Repeated-measures ANOVA with Greenhouse-Geisser sphericity correction (epsilon_GG, p_GG)
  - Holm-Bonferroni multiplicity correction
  - Paired Cohen's d_z and 95% nonparametric bootstrap CI (10,000 resamples)
"""

import itertools
import numpy as np
from scipy import stats


def exact_paired_permutation_test(x, y, max_exact_n=14, n_mc=100000, seed=42):
    """Two-sided paired sign-flip permutation test on mean(x - y)."""
    d = np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    n = len(d)
    obs = abs(float(d.mean()))
    if n == 0 or np.allclose(d, 0.0):
        return float(d.mean()) if n else 0.0, 1.0

    if n <= max_exact_n:
        # Exact enumeration of all 2^n sign flips
        signs = np.array(list(itertools.product([-1.0, 1.0], repeat=n)), dtype=np.float64)
        perm_means = np.abs((signs @ d) / n)
        p_val = float(np.mean(perm_means >= obs - 1e-12))
    else:
        rng = np.random.default_rng(seed)
        signs = rng.choice([-1.0, 1.0], size=(n_mc, n))
        perm_means = np.abs((signs @ d) / n)
        p_val = float((np.sum(perm_means >= obs - 1e-12) + 1) / (n_mc + 1))
    return float(d.mean()), p_val


def bootstrap_mean_diff_ci(x, y, n_boot=10000, alpha=0.05, seed=42):
    """Nonparametric percentile bootstrap CI for mean(x - y) + paired Cohen's d_z."""
    d = np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    n = len(d)
    mean_d = float(d.mean())
    std_d = float(d.std(ddof=1)) if n > 1 else 0.0
    dz = mean_d / std_d if std_d > 1e-12 else 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = d[idx].mean(axis=1)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return {"mean_diff": mean_d, "std_diff": std_d, "ci95_low": lo, "ci95_high": hi, "cohens_dz": float(dz)}


def holm_bonferroni(p_values):
    """Step-down Holm-Bonferroni adjusted p-values."""
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    order = np.argsort(p)
    adj = np.zeros(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj.tolist()


def rm_anova_greenhouse_geisser(matrix):
    """One-factor repeated-measures ANOVA with Greenhouse-Geisser sphericity correction.

    matrix: shape (n_subjects, k_conditions)
    """
    Y = np.asarray(matrix, dtype=np.float64)
    n, k = Y.shape
    grand = Y.mean()
    cond_means = Y.mean(axis=0)
    subj_means = Y.mean(axis=1)

    ss_treat = n * np.sum((cond_means - grand) ** 2)
    ss_subj = k * np.sum((subj_means - grand) ** 2)
    ss_tot = np.sum((Y - grand) ** 2)
    ss_err = max(0.0, ss_tot - ss_treat - ss_subj)

    df1 = k - 1
    df2 = (n - 1) * (k - 1)
    ms_treat = ss_treat / df1
    ms_err = ss_err / df2 if df2 > 0 else np.nan
    F_val = ms_treat / ms_err if ms_err > 1e-15 else np.inf
    p_uncorr = float(stats.f.sf(F_val, df1, df2)) if np.isfinite(F_val) else 0.0

    # Greenhouse-Geisser epsilon_hat from sample covariance S of columns
    S = np.cov(Y, rowvar=False, ddof=1)
    S_mean = S.mean()
    S_row = S.mean(axis=1, keepdims=True)
    S_col = S.mean(axis=0, keepdims=True)
    # Double-centered covariance matrix
    S_dc = S - S_row - S_col + S_mean
    tr_dc = float(np.trace(S_dc))
    tr_dc_sq = float(np.sum(S_dc ** 2))
    if tr_dc_sq > 1e-15 and df1 > 1:
        eps_gg = (tr_dc ** 2) / (df1 * tr_dc_sq)
        eps_gg = float(np.clip(eps_gg, 1.0 / df1, 1.0))
    else:
        eps_gg = 1.0

    df1_gg = df1 * eps_gg
    df2_gg = df2 * eps_gg
    p_gg = float(stats.f.sf(F_val, df1_gg, df2_gg)) if np.isfinite(F_val) else 0.0

    return {
        "n": n,
        "k": k,
        "F": float(F_val),
        "df1": float(df1),
        "df2": float(df2),
        "p_uncorrected": p_uncorr,
        "epsilon_GG": eps_gg,
        "df1_GG": float(df1_gg),
        "df2_GG": float(df2_gg),
        "p_GG": p_gg,
    }


def paired_comparison_table(names, matrix, ref_idx=0):
    """Compare all conditions against ref_idx with exact permutation, Wilcoxon, bootstrap CI, Holm-Bonferroni."""
    Y = np.asarray(matrix, dtype=np.float64)
    ref = Y[:, ref_idx]
    rows = []
    raw_ps = []
    for j, name in enumerate(names):
        if j == ref_idx:
            continue
        diff_mean, p_perm = exact_paired_permutation_test(Y[:, j], ref)
        boot = bootstrap_mean_diff_ci(Y[:, j], ref)
        try:
            _, p_wilc = stats.wilcoxon(Y[:, j] - ref, zero_method="wilcox", method="exact")
            p_wilc = float(p_wilc)
        except Exception:
            p_wilc = 1.0
        raw_ps.append(p_perm)
        rows.append({
            "comparison": f"{name} vs {names[ref_idx]}",
            "mean_diff": boot["mean_diff"],
            "std_diff": boot["std_diff"],
            "ci95_low": boot["ci95_low"],
            "ci95_high": boot["ci95_high"],
            "cohens_dz": boot["cohens_dz"],
            "p_perm_exact": p_perm,
            "p_wilcoxon_exact": p_wilc,
        })
    adj_ps = holm_bonferroni(raw_ps)
    for r, ap in zip(rows, adj_ps):
        r["p_perm_holm"] = ap
    return rows
