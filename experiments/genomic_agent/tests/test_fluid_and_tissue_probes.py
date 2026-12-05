"""Fast CPU-only offline unit tests for `true-step-act-wb-v1`, `minimal-flow-toy-v1`, `kernel-fluid`, `highres-fluid-v1`, and `laminar-fluid-18d-v1`."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch

from experiments.genomic_agent.highres_fluid_kernel import (
    init_highres_fluid_batch,
    permute_highres_state_and_params,
    rollout_highres_pytorch,
)
from experiments.genomic_agent.highres_fluid_probe import (
    ARMS as HIGHRES_ARMS,
    decode_highres_genome,
    make_highres_init_center,
)
from experiments.genomic_agent.kernel_fluid_probe import (
    ARMS as KERNEL_FLUID_ARMS,
    decode_kernel_fluid_genome,
    make_kernel_fluid_init_center,
)
from experiments.genomic_agent.minimal_flow_toy import (
    ARMS as TOY_ARMS,
    decode_toy_genome,
    make_toy_init_center,
)
from experiments.genomic_agent.unified_tissue_kernel import (
    init_true_step_tissue_batch,
    step_true_tick_pytorch,
)
from experiments.genomic_agent.unified_tissue_probe import (
    ARMS as TRUE_STEP_ARMS,
    decode_true_step_genome,
    make_true_step_init_center,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def _assert_all_finite(obj: object, path: str = "root") -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_all_finite(v, f"{path}[{i}]")


def test_new_evidence_jsons_exist_and_finite() -> None:
    """Verify the 4 newly promoted evidence JSONs exist, parse cleanly, and contain zero NaN/Inf."""
    expected = (
        ("docs/evidence/true-step-act-wb-v1/true_step_act_wb_20seed.json", ("mirror_b4", "mirror_s_long")),
        ("docs/evidence/minimal-flow-toy-v1/minimal_flow_toy_results.json", ()),
        ("docs/evidence/highres-fluid-v1/highres_fluid_20seed.json", ("mirror_b4", "mirror_s_long")),
        ("docs/evidence/laminar-fluid-18d-v1/highres_laminar3d_genetics_20seed.json", ("mirror_b4", "mirror_s_long")),
    )
    for rel, worlds in expected:
        p = REPO_ROOT / rel
        assert p.is_file(), f"Missing promoted evidence JSON: {p}"
        payload = json.loads(p.read_text(encoding="utf-8"))
        _assert_all_finite(payload, rel)
        for w in worlds:
            assert w in payload.get("worlds", {}), f"Missing world {w!r} in {rel}"


def test_genome_decoders_and_unbounded_invariants() -> None:
    """Check init-center shapes, finite decoded parameters, and unbounded `d_ticks >= 1` across all 4 suites."""
    gen = torch.Generator(device="cpu").manual_seed(42)

    for spec in TRUE_STEP_ARMS:
        c = make_true_step_init_center(spec)
        assert c.shape == (spec.dim,)
        dec = decode_true_step_genome(spec, c[None, :] + 0.25 * torch.randn((4, spec.dim), generator=gen))
        assert all(torch.isfinite(v).all() for v in dec.values())

    for spec in TOY_ARMS:
        if spec.bptt_boot:
            continue
        c = make_toy_init_center(spec)
        assert c.shape == (spec.dim,)
        dec = decode_toy_genome(spec, c[None, :] + 0.25 * torch.randn((3, spec.dim), generator=gen))
        assert torch.isfinite(dec["z_init_std"]).all()
        assert bool((dec["bg"]["l_field"] > dec["bg"]["l_syn"]).all().item())

    for spec in KERNEL_FLUID_ARMS:
        c = make_kernel_fluid_init_center(spec)
        assert c.shape == (spec.dim,)
        dec = decode_kernel_fluid_genome(spec, c[None, :] + 0.25 * torch.randn((3, spec.dim), generator=gen))
        assert all(torch.isfinite(v).all() for v in dec.values())

    for spec in HIGHRES_ARMS:
        c = make_highres_init_center(spec)
        assert c.shape == (spec.dim,)
        # Deliberately stress extreme positive/negative log-domain logits without artificial clamping
        stress = torch.stack([c, c + 4.5, c - 4.5, torch.zeros_like(c)], dim=0)
        dec = decode_highres_genome(spec, stress)
        assert all(torch.isfinite(v).all() for v in dec.values())
        assert bool((dec["d_ticks"] >= 1).all().item())
        assert bool((dec["d_ticks"].max() > 64).item())
        if not spec.use_noise:
            assert float(dec["sigma_eps"].abs().max().item()) == 0.0
            assert float(dec["np_mix"].abs().max().item()) == 0.0


def test_highres_and_true_step_cpu_dual_perm_equivariance() -> None:
    """Assert simultaneous `(S + M)` permutation equivariance on CPU PyTorch reference rollouts."""
    cpu = torch.device("cpu")
    gen = torch.Generator(device="cpu").manual_seed(1234)
    p_dim, a_dim = 8, 4

    # 1. HighRes Sparse Spatial Fluid (2D_Fluid, 3D_Fluid, 2D_NoFluid)
    pp = torch.randperm(p_dim, generator=gen)
    ap = torch.randperm(a_dim, generator=gen)
    inv_ap = torch.argsort(ap)
    obs = (torch.randint(0, 2, (4, 1, p_dim), generator=gen) * 2 - 1).to(torch.float32)
    tgt = torch.randint(0, a_dim, (4, 1), generator=gen, dtype=torch.int32)
    rdy = torch.ones((4, 1), dtype=torch.uint8)
    obs_perm = obs[:, :, pp].contiguous()
    tgt_perm = inv_ap[tgt.long()].to(torch.int32).contiguous()

    for space_dim, use_fluid, use_noise in ((2, True, False), (3, True, False), (2, False, False), (2, True, True)):
        sb, pb = init_highres_fluid_batch(
            b_size=2,
            space_dim=space_dim,
            port_dim=p_dim,
            n_mid=64,
            action_dim=a_dim,
            birth_seeds=[101, 102],
            device=cpu,
            use_fluid=use_fluid,
            use_noise=use_noise,
            l_syn=0.45,
            z_init_std=1.2,
            sigma_eps=0.15 if use_noise else 0.0,
            np_mix=0.40 if use_noise else 0.0,
            d_ticks=torch.tensor([4, 5], dtype=torch.int32),
            noise_seed=777,
        )
        assert int(pb["s_to_m_shortcuts"]) == 0
        sb_p, pb_p = permute_highres_state_and_params(sb, pb, port_perm=pp, action_perm=ap)

        ht_a = torch.zeros((4, 2), dtype=torch.uint8)
        ht_b = torch.zeros((4, 2), dtype=torch.uint8)
        rollout_highres_pytorch(
            b_size=2, k_start=0, k_end=4, plastic=True, omit_sensory=False, deterministic_noise=False,
            r_hit=1.0, r_miss=-1.0, r_off=0.0, obs_unit=obs, tgt_unit=tgt, rdy_unit=rdy,
            shuffled_rewards=None, state_bufs=sb, param_bufs=pb, rec_ht=ht_a,
        )
        rollout_highres_pytorch(
            b_size=2, k_start=0, k_end=4, plastic=True, omit_sensory=False, deterministic_noise=False,
            r_hit=1.0, r_miss=-1.0, r_off=0.0, obs_unit=obs_perm, tgt_unit=tgt_perm, rdy_unit=rdy,
            shuffled_rewards=None, state_bufs=sb_p, param_bufs=pb_p, rec_ht=ht_b,
        )
        tis_perm_hr = torch.cat([torch.arange(64, dtype=torch.long), 64 + ap], dim=0)
        assert float((sb["u"][:, tis_perm_hr] - sb_p["u"]).abs().max().item()) < 1e-6
        assert float((sb["W_T"][:, :, tis_perm_hr] - sb_p["W_T"]).abs().max().item()) < 1e-6
        assert float((sb["rho"][:, tis_perm_hr] - sb_p["rho"]).abs().max().item()) < 1e-6
        assert int((ht_a != ht_b).sum().item()) == 0
        assert float((sb["reward_sum"] - sb_p["reward_sum"]).abs().max().item()) < 1e-6

    # 2. True-Step Dense `act(W h + b)` Tissue
    n_mid = 32
    sb_t, pb_t = init_true_step_tissue_batch(
        b_size=2, port_dim=p_dim, n_mid=n_mid, action_dim=a_dim,
        birth_seeds=[201, 202], device=cpu, pos_tanh=True, all_tick=False, no_trace=False, compact_only=False,
    )
    tis_perm = torch.cat([torch.arange(n_mid, dtype=torch.long), n_mid + ap], dim=0)
    src_perm = torch.cat([pp, p_dim + tis_perm], dim=0)
    sb_tp = {
        "h": sb_t["h"][:, tis_perm].contiguous(),
        "b": sb_t["b"][:, tis_perm].contiguous(),
        "h_ema": sb_t["h_ema"][:, src_perm].contiguous(),
        "v_0": sb_t["v_0"].clone(),
        "reward_sum": sb_t["reward_sum"].clone(),
        "W": sb_t["W"][:, tis_perm, :][:, :, src_perm].contiguous(),
        "W_T": sb_t["W_T"][:, src_perm, :][:, :, tis_perm].contiguous(),
        "E_b": sb_t["E_b"][:, tis_perm].contiguous(),
        "E_w": sb_t["E_w"][:, tis_perm, :][:, :, src_perm].contiguous(),
        "E_T": sb_t["E_T"][:, src_perm, :][:, :, tis_perm].contiguous(),
    }
    pb_tp = dict(pb_t)
    pb_tp["non_self"] = pb_t["non_self"][tis_perm, :][:, src_perm].contiguous()

    ob_a = {"action": torch.zeros((2,), dtype=torch.int64), "logits": torch.zeros((2, a_dim)), "value": torch.zeros((2,))}
    ob_b = {"action": torch.zeros((2,), dtype=torch.int64), "logits": torch.zeros((2, a_dim)), "value": torch.zeros((2,))}
    g_a = torch.zeros((2, a_dim), dtype=torch.float32)
    g_b = torch.zeros((2, a_dim), dtype=torch.float32)

    for k in range(4):
        step_true_tick_pytorch(
            b_size=2, port_dim=p_dim, n_mid=n_mid, action_dim=a_dim, trial_k=k, n_ticks_per_trial=2,
            plastic=True, deterministic_noise=True, x_trial=obs[k].expand(2, p_dim),
            tgt_k=tgt[k].long().expand(2), rdy_k=rdy[k].bool().expand(2), shuf_r_k=None,
            state_bufs=sb_t, param_bufs=pb_t, out_bufs=ob_a,
        )
        step_true_tick_pytorch(
            b_size=2, port_dim=p_dim, n_mid=n_mid, action_dim=a_dim, trial_k=k, n_ticks_per_trial=2,
            plastic=True, deterministic_noise=True, x_trial=obs_perm[k].expand(2, p_dim),
            tgt_k=tgt_perm[k].long().expand(2), rdy_k=rdy[k].bool().expand(2), shuf_r_k=None,
            state_bufs=sb_tp, param_bufs=pb_tp, out_bufs=ob_b,
        )
    assert float((ob_a["logits"][:, ap] - ob_b["logits"]).abs().max().item()) < 1e-5
    assert float((sb_t["reward_sum"] - sb_tp["reward_sum"]).abs().max().item()) == 0.0
