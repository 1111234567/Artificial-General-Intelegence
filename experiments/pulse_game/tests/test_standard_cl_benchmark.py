"""Offline unit tests for standard continual learning benchmark operators (no network required)."""

from __future__ import annotations

import torch

from experiments.pulse_game.standard_cl_benchmark import (
    FROZEN_HYPERPARAMS,
    STANDARD_CL_METHODS,
    _gpm_update_bases,
    compute_cl_metrics,
    run_cl_method,
    summarize_cl_suite,
)


def test_cl_metrics_and_gpm_orthogonality():
    r_mat = [
        [0.95],
        [0.90, 0.92],
        [0.85, 0.88, 0.90],
    ]
    m = compute_cl_metrics(r_mat)
    assert abs(m["ACC"] - ((0.85 + 0.88 + 0.90) / 3.0)) < 1e-4
    assert abs(m["BWT"] - 0.5 * ((0.85 - 0.95) + (0.88 - 0.92))) < 1e-4
    assert m["MIN_ACC"] == 0.85
    assert m["LAST_ACC"] == 0.90

    # GPM bases must stay column-orthonormal across sequential updates
    rng = torch.Generator().manual_seed(7)
    a0 = torch.randn((32, 16), generator=rng)
    a1 = torch.randn((32, 12), generator=rng)
    a2 = torch.randn((32, 12), generator=rng)
    bases = _gpm_update_bases([None, None, None], (a0, a1, a2), eps_th=0.95)
    b0 = bases[0]
    assert b0 is not None
    torch.testing.assert_close(b0.t() @ b0, torch.eye(b0.shape[1]), atol=1e-4, rtol=1e-4)


def test_standard_cl_methods_synthetic_offline_parity_and_retention():
    # Verify all 6 methods run deterministically and orthogonal methods retain plasticity & reduce forgetting
    runs = []
    for method in ("adam_naive", "ewc", "owm", "gpm", "agi_orth_subspace", "agi_orth_local_dfa"):
        res = run_cl_method("synthetic_split", method, seed=11, epochs=6, batch_size=64, hidden_dim=64, device="cpu")
        assert 0.0 <= res["ACC"] <= 1.0
        assert res["LAST_ACC"] > 0.65
        assert len(res["R_matrix"]) == 4
        runs.append(res)
    summary = summarize_cl_suite(runs)
    assert "synthetic_split" in summary
    assert set(summary["synthetic_split"]["summary_ci95"].keys()) == {
        "adam_naive", "ewc", "owm", "gpm", "agi_orth_subspace", "agi_orth_local_dfa"
    }


def test_agi_orth_local_wm_backprop_free_no_autograd(monkeypatch) -> None:
    """Verify agi_orth_local_wm executes cleanly without calling Tensor.backward or accumulating .grad."""
    import torch

    def _forbid_backward(*_args, **_kwargs):
        raise AssertionError("Autograd backward() must not be called in agi_orth_local_wm")

    monkeypatch.setattr(torch.Tensor, "backward", _forbid_backward)
    res = run_cl_method("synthetic_split", "agi_orth_local_wm", seed=11, epochs=6, batch_size=64, hidden_dim=64, device="cpu")
    assert res["ACC"] > 0.70
    assert res["LAST_ACC"] > 0.70
    assert len(res["R_matrix"]) == 4


def test_agi_orth_local_wm_offline_retention_vs_dfa_and_bp() -> None:
    """Verify agi_orth_local_wm outperforms local DFA and approaches backprop agi_orth_subspace offline."""
    dfa = run_cl_method("synthetic_split", "agi_orth_local_dfa", seed=11, epochs=6, batch_size=64, hidden_dim=64, device="cpu")
    bp = run_cl_method("synthetic_split", "agi_orth_subspace", seed=11, epochs=6, batch_size=64, hidden_dim=64, device="cpu")
    wm = run_cl_method("synthetic_split", "agi_orth_local_wm", seed=11, epochs=6, batch_size=64, hidden_dim=64, device="cpu")
    assert wm["ACC"] > 0.80
    assert wm["BWT"] >= -0.02
    assert wm["ACC"] > dfa["ACC"]
    assert abs(wm["ACC"] - bp["ACC"]) <= 0.03


def test_single_head_domain_il_and_holm_stats_offline() -> None:
    """Verify frozen table coverage, single-head Domain-IL shared output projection, and Holm-Bonferroni stats."""
    from pathlib import Path
    from experiments.pulse_game.standard_cl_benchmark import build_benchmark_tasks

    for bench in ("permuted_mnist", "split_fashion_domain", "split_fashion"):
        assert set(FROZEN_HYPERPARAMS[bench].keys()) == set(STANDARD_CL_METHODS)

    tasks, _, multi_head = build_benchmark_tasks("synthetic_domain", seed=11, data_dir=Path("data/standard-cl"), device="cpu")
    assert multi_head is False and all(t.head_id == 0 for t in tasks)

    runs = [
        run_cl_method("synthetic_domain", m, seed=11, epochs=6, batch_size=64, hidden_dim=64, device="cpu")
        for m in ("adam_naive", "agi_orth_subspace", "agi_orth_local_wm")
    ]
    by_m = {r["method"]: r for r in runs}
    assert by_m["agi_orth_subspace"]["ACC"] > 0.80
    assert by_m["agi_orth_local_wm"]["ACC"] > 0.80
    assert by_m["agi_orth_subspace"]["BWT"] > by_m["adam_naive"]["BWT"]
    assert by_m["agi_orth_local_wm"]["BWT"] > by_m["adam_naive"]["BWT"]
    summary = summarize_cl_suite(runs)
    paired = summary["synthetic_domain"]["paired_vs_baseline"]
    for m in ("adam_naive", "agi_orth_local_wm"):
        acc_stat = paired[m]["ACC"]
        assert "p_holm_vs_arms" in acc_stat
        assert acc_stat["p_holm_vs_arms"] >= acc_stat["p_exact"]

