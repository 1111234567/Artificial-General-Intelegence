"""Unified statistical evaluation protocol (`continual-stats-v1`).

Enforces strict dev/eval seed isolation (`m=5` calibration on `1901..1905`,
`n=20` held-out evaluation on `2001..2020`), pre-declared single primary metric
(`ACC`), exact vectorized two-sided paired sign-permutation testing, percentile
bootstrap 95% CIs, paired Cohen's d_z, Holm-Bonferroni FWER control on the
primary endpoint, Benjamini-Hochberg FDR across secondary arms x metrics, and
automated anti-spin audit flags.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

DEV_SEEDS_V1: tuple[int, ...] = (1901, 1902, 1903, 1904, 1905)
EVAL_SEEDS_V1: tuple[int, ...] = tuple(range(2001, 2021))

PRIMARY_METRIC = "ACC"
SECONDARY_METRICS: tuple[str, ...] = (
    "BWT",
    "MIN_ACC",
    "DIAG_ACC",
    "FWT",
    "EARLY_ACC",
    "OOD_D12_ACC",
)
ALL_METRICS: tuple[str, ...] = (PRIMARY_METRIC, *SECONDARY_METRICS)

_T_CRIT_975: dict[int, float] = {
    1: 12.706205,
    2: 4.302653,
    3: 3.182446,
    4: 2.776445,
    5: 2.570582,
    6: 2.446912,
    7: 2.364624,
    8: 2.306004,
    9: 2.262157,
    10: 2.228139,
    11: 2.200985,
    12: 2.178813,
    13: 2.160369,
    14: 2.144787,
    15: 2.131450,
    16: 2.119905,
    17: 2.109816,
    18: 2.100922,
    19: 2.093024,
    20: 2.085963,
    24: 2.063899,
    29: 2.045230,
}


def _t_crit_95(n: int) -> float:
    if n <= 1:
        return 0.0
    df = n - 1
    if df in _T_CRIT_975:
        return _T_CRIT_975[df]
    return 1.959964 if df > 60 else 2.021075


def exact_paired_sign_perm_pvalue(diffs: list[float] | np.ndarray) -> float:
    """Exact two-sided paired sign-permutation p-value (exact 2^m enumeration up to m=20)."""
    arr = np.asarray(diffs, dtype=np.float64)
    m = int(arr.size)
    if m == 0:
        return 1.0
    obs = abs(float(np.mean(arr)))
    if obs <= 1e-12:
        return 1.0

    if m <= 20:
        total = 1 << m
        chunk = 65536
        bit_pos = np.arange(m, dtype=np.uint32)[None, :]
        ge = 0
        for start in range(0, total, chunk):
            end = min(total, start + chunk)
            masks = np.arange(start, end, dtype=np.uint32)[:, None]
            signs = 2.0 * ((masks >> bit_pos) & 1).astype(np.float64) - 1.0
            means = np.abs((signs @ arr) / float(m))
            ge += int(np.sum(means >= obs - 1e-12))
        return float(ge / total)

    rng = np.random.default_rng(20261130)
    n_perm = 100000
    signs = rng.choice((-1.0, 1.0), size=(n_perm, m))
    means = np.abs(np.mean(signs * arr[None, :], axis=1))
    return float((np.sum(means >= obs - 1e-12) + 1) / (n_perm + 1))


def bootstrap_ci95(
    vals: list[float] | np.ndarray,
    *,
    n_boot: int = 4000,
    seed: int = 20261130,
) -> tuple[float, float]:
    """Deterministic percentile 95% bootstrap confidence interval."""
    arr = np.asarray(vals, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return 0.0, 0.0
    if n == 1 or float(np.std(arr)) <= 1e-12:
        val = float(np.mean(arr))
        return val, val
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_boot), n))
    means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def paired_cohens_dz(diffs: list[float] | np.ndarray) -> float:
    """Compute paired Cohen's d_z = mean(diffs) / std(diffs, ddof=1)."""
    arr = np.asarray(diffs, dtype=np.float64)
    if arr.size < 2:
        return 0.0
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1))
    if sd <= 1e-12:
        return 0.0 if abs(mean) <= 1e-12 else float(math.copysign(99.0, mean))
    return float(mean / sd)


def holm_bonferroni_adjust(pvals: dict[Any, float]) -> dict[Any, float]:
    """Holm-Bonferroni step-down family-wise error rate adjustment."""
    if not pvals:
        return {}
    ordered = sorted(pvals.items(), key=lambda kv: (float(kv[1]), str(kv[0])))
    k = len(ordered)
    adjusted: dict[Any, float] = {}
    running_max = 0.0
    for idx, (key, raw_p) in enumerate(ordered):
        step_p = min(1.0, max(0.0, float(raw_p)) * float(k - idx))
        running_max = max(running_max, step_p)
        adjusted[key] = min(1.0, running_max)
    return adjusted


def benjamini_hochberg_adjust(pvals: dict[Any, float]) -> dict[Any, float]:
    """Benjamini-Hochberg step-up false discovery rate (FDR) q-values."""
    if not pvals:
        return {}
    ordered = sorted(pvals.items(), key=lambda kv: (float(kv[1]), str(kv[0])))
    m = len(ordered)
    raw_q = [min(1.0, max(0.0, float(raw_p)) * float(m) / float(rank + 1)) for rank, (_, raw_p) in enumerate(ordered)]
    for idx in range(m - 2, -1, -1):
        raw_q[idx] = min(raw_q[idx], raw_q[idx + 1])
    return {ordered[idx][0]: float(min(1.0, raw_q[idx])) for idx in range(m)}


def summarize_track_runs(
    runs: list[dict[str, Any]],
    *,
    baseline_arm: str = "local_wm_dendrite",
    fields: tuple[str, ...] = ALL_METRICS,
) -> dict[str, Any]:
    """Summarize one benchmark track under `continual-stats-v1` with audit flags."""
    by_arm: dict[str, list[dict[str, Any]]] = {}
    for r in runs:
        by_arm.setdefault(str(r["arm"]), []).append(r)

    summary_ci95: dict[str, dict[str, Any]] = {}
    for arm, rows in by_arm.items():
        n = len(rows)
        t_val = _t_crit_95(n)
        arm_stats: dict[str, Any] = {"n": n}
        for f in fields:
            vals = np.asarray([float(r[f]) for r in rows], dtype=np.float64)
            mean = float(np.mean(vals))
            std = float(np.std(vals, ddof=1)) if n > 1 else 0.0
            ci_h = float(t_val * std / math.sqrt(n)) if n > 1 else 0.0
            b_lo, b_hi = bootstrap_ci95(vals)
            arm_stats[f] = {
                "mean": round(mean, 4),
                "std": round(std, 4),
                "ci95_half": round(ci_h, 4),
                "boot_ci95_low": round(b_lo, 4),
                "boot_ci95_high": round(b_hi, 4),
                "min": round(float(np.min(vals)), 4),
                "max": round(float(np.max(vals)), 4),
            }
        summary_ci95[arm] = arm_stats

    paired_vs_baseline: dict[str, dict[str, Any]] = {}
    raw_primary_pvals: dict[str, float] = {}
    raw_matrix_pvals: dict[tuple[str, str], float] = {}

    if baseline_arm in by_arm:
        base_by_seed = {int(r["seed"]): r for r in by_arm[baseline_arm]}
        for arm, rows in by_arm.items():
            if arm == baseline_arm:
                continue
            by_seed = {int(r["seed"]): r for r in rows}
            shared_seeds = sorted(set(base_by_seed) & set(by_seed))
            if not shared_seeds:
                continue
            arm_pair: dict[str, Any] = {"m": len(shared_seeds), "baseline": baseline_arm}
            t_val = _t_crit_95(len(shared_seeds))
            for f in fields:
                diffs = [float(by_seed[s][f]) - float(base_by_seed[s][f]) for s in shared_seeds]
                arr = np.asarray(diffs, dtype=np.float64)
                d_mean = float(np.mean(arr))
                d_std = float(np.std(arr, ddof=1)) if len(diffs) > 1 else 0.0
                d_ci = float(t_val * d_std / math.sqrt(len(diffs))) if len(diffs) > 1 else 0.0
                b_lo, b_hi = bootstrap_ci95(arr)
                dz = paired_cohens_dz(arr)
                pval = exact_paired_sign_perm_pvalue(arr)
                raw_matrix_pvals[(arm, f)] = pval
                if f == PRIMARY_METRIC:
                    raw_primary_pvals[arm] = pval
                arm_pair[f] = {
                    "diff_mean": round(d_mean, 4),
                    "diff_ci95_half": round(d_ci, 4),
                    "boot_diff_ci95_low": round(b_lo, 4),
                    "boot_diff_ci95_high": round(b_hi, 4),
                    "cohens_dz": round(dz, 4),
                    "p_exact": round(pval, 6),
                }
            paired_vs_baseline[arm] = arm_pair

        holm_primary = holm_bonferroni_adjust(raw_primary_pvals)
        bh_matrix = benjamini_hochberg_adjust(raw_matrix_pvals)
        for arm, arm_pair in paired_vs_baseline.items():
            if PRIMARY_METRIC in arm_pair and arm in holm_primary:
                arm_pair[PRIMARY_METRIC]["p_holm_primary"] = round(holm_primary[arm], 6)
            for f in fields:
                if (arm, f) in bh_matrix:
                    arm_pair[f]["q_bh_track"] = round(bh_matrix[(arm, f)], 6)

    # Automated anti-spin audit checks
    ablation_beats_primary: list[str] = []
    plasticity_stability_tradeoff = False
    ablation_arms = ("local_wm_soma_only", "local_wm_no_orth", "local_dfa_dendrite")
    if baseline_arm in summary_ci95:
        base_acc = float(summary_ci95[baseline_arm][PRIMARY_METRIC]["mean"])
        for arm in ablation_arms:
            if arm in paired_vs_baseline and PRIMARY_METRIC in paired_vs_baseline[arm]:
                arm_acc = float(summary_ci95[arm][PRIMARY_METRIC]["mean"])
                p_holm = float(paired_vs_baseline[arm][PRIMARY_METRIC].get("p_holm_primary", 1.0))
                if arm_acc > base_acc and p_holm < 0.05:
                    ablation_beats_primary.append(arm)
        if "local_wm_no_orth" in paired_vs_baseline:
            no_orth_p = paired_vs_baseline["local_wm_no_orth"]
            if (
                "DIAG_ACC" in no_orth_p
                and "BWT" in no_orth_p
                and no_orth_p["DIAG_ACC"]["diff_mean"] > 0.0
                and no_orth_p["DIAG_ACC"]["p_exact"] < 0.05
                and no_orth_p["BWT"]["diff_mean"] < 0.0
            ):
                plasticity_stability_tradeoff = True

    return {
        "protocol_version": "continual-stats-v1",
        "primary_metric": PRIMARY_METRIC,
        "summary_ci95": summary_ci95,
        "paired_vs_baseline": paired_vs_baseline,
        "audit_flags": {
            "ablation_beats_primary": sorted(ablation_beats_primary),
            "plasticity_stability_tradeoff": plasticity_stability_tradeoff,
        },
    }
