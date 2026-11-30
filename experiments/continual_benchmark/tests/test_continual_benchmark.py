"""Offline unit and symmetry tests for `experiments/continual_benchmark` (`continual-standard-v1`)."""

from __future__ import annotations

import numpy as np
import torch

from experiments.continual_benchmark.models import (
    DualCompartmentBPTTModel,
    init_organism_weights,
    jit_local_rollout_train,
    permute_organism_weights,
    reference_local_rollout_train,
)
from experiments.continual_benchmark.runner import (
    BENCHMARK_ARMS,
    BENCHMARK_TRACKS_V1,
    LOCKED_HPARAMS_V1,
    run_benchmark_arm,
    summarize_benchmark_suite,
)
from experiments.continual_benchmark.stats import (
    DEV_SEEDS_V1,
    EVAL_SEEDS_V1,
    benjamini_hochberg_adjust,
    bootstrap_ci95,
    exact_paired_sign_perm_pvalue,
    holm_bonferroni_adjust,
    paired_cohens_dz,
    summarize_track_runs,
)
from experiments.continual_benchmark.tasks import build_track_tasks


def test_stats_v1_exact_perm20_holm_bh_cohen_and_audit_flags() -> None:
    """Verify exact m=20 vectorized p-value floor, small-m exactness, Holm/BH monotonicity, Cohen d_z, and audit flags."""
    # Exact floor for m=20 all-same-sign differences: 2 / 2^20
    p20 = exact_paired_sign_perm_pvalue([0.05 + 0.001 * i for i in range(20)])
    assert abs(p20 - (2.0 / float(1 << 20))) < 1e-12

    # Small sample equivalence with naive 2^m enumeration
    diffs_small = [0.03, -0.01, 0.04, 0.02, 0.05]
    ge = 0
    obs = abs(sum(diffs_small) / 5.0)
    for mask in range(1 << 5):
        s = [1.0 if ((mask >> i) & 1) else -1.0 for i in range(5)]
        if abs(sum(d * s_i for d, s_i in zip(diffs_small, s)) / 5.0) >= obs - 1e-12:
            ge += 1
    assert abs(exact_paired_sign_perm_pvalue(diffs_small) - (ge / 32.0)) < 1e-12

    lo, hi = bootstrap_ci95([0.80 + 0.01 * i for i in range(20)])
    assert lo < hi
    assert abs(paired_cohens_dz([0.01, 0.02, 0.03, 0.04, 0.05]) - (3.0 / np.sqrt(2.5))) < 1e-9

    holm = holm_bonferroni_adjust({"a": 0.001, "b": 0.02, "c": 0.40})
    assert holm["a"] <= holm["b"] <= holm["c"]
    assert abs(holm["a"] - 0.003) < 1e-12
    bh = benjamini_hochberg_adjust({("a", "ACC"): 0.002, ("b", "ACC"): 0.03, ("c", "ACC"): 0.5})
    assert bh[("a", "ACC")] <= bh[("b", "ACC")] <= bh[("c", "ACC")]

    # Trigger automated audit flags: ablation beats baseline significantly + tradeoff
    runs = []
    for i in range(10):
        s = 2001 + i
        base_kw = {"BWT": -0.01, "MIN_ACC": 0.85, "DIAG_ACC": 0.88, "FWT": 0.5, "EARLY_ACC": 0.7, "OOD_D12_ACC": 0.8}
        runs.append({"track": "t", "arm": "local_wm_dendrite", "seed": s, "ACC": 0.80, **base_kw})
        runs.append({"track": "t", "arm": "local_wm_soma_only", "seed": s, "ACC": 0.86, **base_kw})
        runs.append({"track": "t", "arm": "local_wm_no_orth", "seed": s, "ACC": 0.72, "BWT": -0.15, "MIN_ACC": 0.60, "DIAG_ACC": 0.94, "FWT": 0.5, "EARLY_ACC": 0.7, "OOD_D12_ACC": 0.7})
    st = summarize_track_runs(runs, baseline_arm="local_wm_dendrite")
    assert st["audit_flags"]["ablation_beats_primary"] == ["local_wm_soma_only"]
    assert st["audit_flags"]["plasticity_stability_tradeoff"] is True


def test_seed_protocol_disjoint_and_sample_sizes() -> None:
    """Verify strict m=5 dev vs n=20 eval isolation and complete hyperparameter table coverage."""
    assert len(DEV_SEEDS_V1) == 5
    assert len(EVAL_SEEDS_V1) == 20
    assert set(DEV_SEEDS_V1).isdisjoint(set(EVAL_SEEDS_V1))
    assert set(LOCKED_HPARAMS_V1.keys()) == set(BENCHMARK_TRACKS_V1)
    for trk in BENCHMARK_TRACKS_V1:
        assert set(LOCKED_HPARAMS_V1[trk].keys()) == set(BENCHMARK_ARMS)


def test_local_arms_strictly_backprop_free_no_autograd(monkeypatch) -> None:
    """Forbid Tensor.backward globally and verify all 5 local arms run without autograd and with zero extra params."""
    def _forbid_backward(*_args, **_kwargs):
        raise AssertionError("Autograd Tensor.backward() must never execute in local arms")

    monkeypatch.setattr(torch.Tensor, "backward", _forbid_backward)
    base_params = run_benchmark_arm("synthetic_seq_delay", "local_wm_dendrite", seed=1901, epochs=1, batch_size=64, device="cpu")["param_count"]
    for arm in ("local_wm_dendrite", "local_wm_soma_only", "local_wm_no_orth", "local_dfa_dendrite", "local_pou_dendrite"):
        res = run_benchmark_arm("synthetic_seq_delay", arm, seed=1901, epochs=2, batch_size=64, device="cpu")
        assert 0.0 <= res["ACC"] <= 1.0
        assert 0.0 <= res["OOD_D12_ACC"] <= 1.0
        assert res["param_count"] == base_params


def test_jit_local_rollout_matches_reference_step_by_step() -> None:
    """Ensure TorchScript rollout, pure-Python reference, and BPTT forward logits agree <1e-5."""
    weights = init_organism_weights(101, port_dim=16, stim_steps=6, n_classes=4, device="cpu")
    g = torch.Generator(device="cpu").manual_seed(42)
    xb = torch.randn((8, 6, 16), generator=g)
    nz = torch.randn((8, 3, 16), generator=g) * 0.12

    for use_dend in (True, False):
        jit_out = jit_local_rollout_train(
            xb,
            nz,
            weights["phase_bank"],
            weights["W_rf"],
            weights["b_rf"],
            weights["W_loc"],
            weights["W_cross"],
            weights["idx_cross"],
            weights["U_h"],
            weights["b_h"],
            weights["U_d"],
            weights["b_d"],
            weights["W_out"],
            weights["b_out"],
            weights["tau_h"],
            use_dend,
        )
        ref_out = reference_local_rollout_train(xb, nz, weights, use_dend=use_dend)
        for tj, tr in zip(jit_out, ref_out):
            torch.testing.assert_close(tj, tr, atol=1e-5, rtol=1e-5)

        bptt = DualCompartmentBPTTModel(weights)
        with torch.no_grad():
            bptt_logits = bptt(xb, nz, use_dend=use_dend)
        torch.testing.assert_close(jit_out[0], bptt_logits, atol=1e-5, rtol=1e-5)


def test_dual_compartment_port_and_action_algebraic_equivariance() -> None:
    """Simultaneous sensory-port and motor-action permutations preserve logits, states, and traces <1e-5."""
    weights = init_organism_weights(202, port_dim=16, stim_steps=6, n_classes=4, device="cpu")
    g = torch.Generator(device="cpu").manual_seed(99)
    pp = torch.randperm(16, generator=g)
    ap = torch.randperm(4, generator=g)
    inv_ap = torch.argsort(ap)
    w_perm = permute_organism_weights(weights, port_perm=pp, action_perm=ap)

    xb = torch.randn((6, 6, 16), generator=g)
    nz = torch.randn((6, 3, 16), generator=g) * 0.12
    xb_p = xb[:, :, pp]
    nz_p = nz[:, :, pp]

    out_ref = reference_local_rollout_train(xb, nz, weights, use_dend=True)
    out_p = reference_local_rollout_train(xb_p, nz_p, w_perm, use_dend=True)
    # Permuted logits map cleanly via inv_ap; internal z_final & traces match identically
    torch.testing.assert_close(out_ref[0], out_p[0][:, inv_ap], atol=1e-5, rtol=1e-5)
    for tj, tp in zip(out_ref[1:], out_p[1:]):
        torch.testing.assert_close(tj, tp, atol=1e-5, rtol=1e-5)


def test_synthetic_seq_delay_dendrite_and_orth_separation() -> None:
    """Offline end-to-end check verifying orthogonal subspace reduces forgetting and produces finite metrics."""
    runs = []
    for arm in ("local_wm_dendrite", "local_wm_no_orth", "bptt_agi_orth"):
        res = run_benchmark_arm("synthetic_seq_delay", arm, seed=2001, epochs=12, batch_size=32, device="cpu")
        assert np.isfinite(res["ACC"])
        assert len(res["R_matrix"]) == 3
        runs.append(res)
    by_arm = {r["arm"]: r for r in runs}
    assert by_arm["local_wm_dendrite"]["ACC"] > 0.62
    assert by_arm["local_wm_dendrite"]["BWT"] > by_arm["local_wm_no_orth"]["BWT"] + 0.05
    suite = summarize_benchmark_suite(runs)
    assert "synthetic_seq_delay" in suite
    assert "paired_vs_baseline" in suite["synthetic_seq_delay"]
