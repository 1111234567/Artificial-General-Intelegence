"""Fast pure-FP32 unit tests for the minimal non-bio directed graph (`minimal-graph-v1`)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re

import pytest
import torch

from experiments.genomic_agent.minimal_ablation_study import (
    _assert_finite_json,
    _permute_state_and_params,
    make_world_config,
    step_minimal_pytorch,
)
from experiments.genomic_agent.minimal_compact_study import COMPACT_ARM_BY_NAME, init_compact_batch, make_compact_init_center
from experiments.genomic_agent.minimal_cuda_kernel import minimal_nvrtc_step
from experiments.genomic_agent.minimal_floor_study import (
    NOREC8_DIM,
    init_norec8_batch,
    make_norec8_init_center,
)
from experiments.genomic_agent.organism import sample_gumbel_stream
from experiments.genomic_agent.v3_organism import MixedHorizonRevisitConfig, MixedHorizonRevisitWorld
from experiments.genomic_agent.world import DEV_WORLD_SEEDS

REPO_ROOT = Path(__file__).resolve().parents[3]


def _make_out_bufs(b_size: int, action_dim: int, device: torch.device) -> dict[str, torch.Tensor]:
    return {
        "action": torch.zeros((b_size,), dtype=torch.int64, device=device),
        "logits": torch.zeros((b_size, action_dim), dtype=torch.float32, device=device),
        "value": torch.zeros((b_size,), dtype=torch.float32, device=device),
    }


def test_minimal_norec8_and_readout12_structural_zero_leakage() -> None:
    """Assert strict 0.0 on zeroed topology, initial weights, and internal plasticity over 20 plastic steps."""
    cfg = make_world_config()
    p_dim, n_neu, a_dim = cfg.port_dim, 24, cfg.action_dim
    i_sl = slice(p_dim, p_dim + n_neu)
    m_sl = slice(p_dim + n_neu, p_dim + n_neu + a_dim)
    gen = torch.Generator(device="cpu").manual_seed(11)
    gumbels = sample_gumbel_stream(20, 3, a_dim, seed=21, device=torch.device("cpu"))

    # 1. NoRec_8_diag: valid[I<-I/I<-M]=0, W_init[I<-I/I<-M/M<-I]=0, lr[I<-*]=0
    rg8 = make_norec8_init_center()[None, :] + 0.5 * torch.randn((3, NOREC8_DIM), generator=gen, dtype=torch.float32)
    rg8[:, 3] = 1.5
    sb8, pb8 = init_norec8_batch(
        raw_genomes=rg8, birth_seeds=[1, 2, 3], port_dim=p_dim, num_neurons=n_neu, action_dim=a_dim, device=torch.device("cpu")
    )
    assert float(pb8["valid"][:, i_sl, i_sl].abs().max().item()) == 0.0
    assert float(pb8["valid"][:, i_sl, m_sl].abs().max().item()) == 0.0
    assert float(pb8["W_init"][:, i_sl, i_sl].abs().max().item()) == 0.0
    assert float(pb8["W_init"][:, i_sl, m_sl].abs().max().item()) == 0.0
    assert float(pb8["W_init"][:, m_sl, i_sl].abs().max().item()) == 0.0
    assert float(pb8["lr_mat"][:, i_sl, :].abs().max().item()) == 0.0

    ob8 = _make_out_bufs(3, a_dim, torch.device("cpu"))
    prev_r = torch.zeros((3,), dtype=torch.float32)
    for t in range(20):
        xt = torch.randn((3, p_dim), generator=gen, dtype=torch.float32)
        step_minimal_pytorch(
            b_size=3, port_dim=p_dim, num_neurons=n_neu, action_dim=a_dim, t_step=t,
            plastic=True, use_gate=True, use_elig=False, use_ema=True, use_syn_v=True, single_w=False, deterministic=False,
            x_t=xt, prev_reward=prev_r, gumbel_noise=gumbels[t], lesion_mask=None, state_bufs=sb8, param_bufs=pb8, out_bufs=ob8,
        )
        prev_r = torch.randn((3,), generator=gen, dtype=torch.float32)
    assert sb8["W_d"] is not None
    assert float(sb8["W_d"][:, : p_dim + n_neu, :].abs().max().item()) == 0.0
    assert float(sb8["W_d"][:, m_sl, i_sl].abs().max().item()) > 1e-4

    # 2. ReadoutOnly_12: preserves valid[I<-I/I<-M] & W_init, keeps lr[I<-*] & 20-step W_d[I<-*] == 0.0
    ro_spec = COMPACT_ARM_BY_NAME["ReadoutOnly_12"]
    rg12 = make_compact_init_center(ro_spec)[None, :] + 0.5 * torch.randn((3, ro_spec.dim), generator=gen, dtype=torch.float32)
    rg12[:, 7] = 1.5
    sb12, pb12 = init_compact_batch(
        spec=ro_spec, raw_genomes=rg12, birth_seeds=[4, 5, 6], port_dim=p_dim, num_neurons=n_neu, action_dim=a_dim, device=torch.device("cpu")
    )
    assert float(pb12["lr_mat"][:, i_sl, :].abs().max().item()) == 0.0
    ob12 = _make_out_bufs(3, a_dim, torch.device("cpu"))
    prev_r = torch.zeros((3,), dtype=torch.float32)
    for t in range(20):
        xt = torch.randn((3, p_dim), generator=gen, dtype=torch.float32)
        step_minimal_pytorch(
            b_size=3, port_dim=p_dim, num_neurons=n_neu, action_dim=a_dim, t_step=t,
            plastic=True, use_gate=True, use_elig=False, use_ema=True, use_syn_v=True, single_w=False, deterministic=False,
            x_t=xt, prev_reward=prev_r, gumbel_noise=gumbels[t], lesion_mask=None, state_bufs=sb12, param_bufs=pb12, out_bufs=ob12,
        )
        prev_r = torch.randn((3,), generator=gen, dtype=torch.float32)
    assert sb12["W_d"] is not None
    assert float(sb12["W_d"][:, i_sl, :].abs().max().item()) == 0.0
    assert float(sb12["W_d"][:, m_sl, i_sl].abs().max().item()) > 1e-4


def test_minimal_dual_permutation_equivariance_pure_fp32() -> None:
    """Assert exact 0.0 dual sensory+action permutation equivariance for Compact_15_fixT & NoRec_8_diag."""
    cfg = MixedHorizonRevisitConfig(era_lengths=(8, 6, 6, 6, 6, 6))
    p_dim, n_neu, a_dim = cfg.port_dim, 24, cfg.action_dim
    seeds = list(DEV_WORLD_SEEDS[:3])
    b_sz = len(seeds)
    port_perm = torch.tensor([7, 0, 11, 2, 9, 4, 1, 10, 3, 6, 8, 5], dtype=torch.long)
    action_perm = torch.tensor([3, 1, 4, 0, 2], dtype=torch.long)
    gen = torch.Generator(device="cpu").manual_seed(33)
    dev = torch.device("cpu")

    for kind in ("Compact_15_fixT", "NoRec_8_diag"):
        if kind == "NoRec_8_diag":
            rg = make_norec8_init_center()[None, :] + 0.4 * torch.randn((b_sz, NOREC8_DIM), generator=gen, dtype=torch.float32)
            sb_o, pb_o = init_norec8_batch(
                raw_genomes=rg, birth_seeds=[10 + k for k in range(b_sz)], port_dim=p_dim, num_neurons=n_neu, action_dim=a_dim, device=dev
            )
        else:
            spec = COMPACT_ARM_BY_NAME[kind]
            rg = make_compact_init_center(spec)[None, :] + 0.4 * torch.randn((b_sz, spec.dim), generator=gen, dtype=torch.float32)
            sb_o, pb_o = init_compact_batch(
                spec=spec, raw_genomes=rg, birth_seeds=[10 + k for k in range(b_sz)], port_dim=p_dim, num_neurons=n_neu, action_dim=a_dim, device=dev
            )

        sb_p, pb_p = _permute_state_and_params(sb_o, pb_o, port_perm, action_perm, p_dim, n_neu, a_dim)
        w_o = MixedHorizonRevisitWorld(seeds, split="dev", config=cfg, device=dev)
        w_p = w_o.clone_with_permutations(port_perm=port_perm, action_perm=action_perm)
        x_o, x_p = w_o.reset(), w_p.reset()
        g_o = sample_gumbel_stream(25, b_sz, a_dim, seed=99, device=dev)
        g_p = g_o[:, :, action_perm].contiguous()
        ob_o, ob_p = _make_out_bufs(b_sz, a_dim, dev), _make_out_bufs(b_sz, a_dim, dev)
        r_o, r_p = torch.zeros((b_sz,), dtype=torch.float32), torch.zeros((b_sz,), dtype=torch.float32)
        for t in range(25):
            step_minimal_pytorch(
                b_size=b_sz, port_dim=p_dim, num_neurons=n_neu, action_dim=a_dim, t_step=t,
                plastic=True, use_gate=True, use_elig=False, use_ema=True, use_syn_v=True, single_w=False, deterministic=False,
                x_t=x_o, prev_reward=r_o, gumbel_noise=g_o[t], lesion_mask=None, state_bufs=sb_o, param_bufs=pb_o, out_bufs=ob_o,
            )
            step_minimal_pytorch(
                b_size=b_sz, port_dim=p_dim, num_neurons=n_neu, action_dim=a_dim, t_step=t,
                plastic=True, use_gate=True, use_elig=False, use_ema=True, use_syn_v=True, single_w=False, deterministic=False,
                x_t=x_p, prev_reward=r_p, gumbel_noise=g_p[t], lesion_mask=None, state_bufs=sb_p, param_bufs=pb_p, out_bufs=ob_p,
            )
            assert float((ob_p["logits"] - ob_o["logits"][:, action_perm]).abs().max().item()) == 0.0
            assert float((ob_p["value"] - ob_o["value"]).abs().max().item()) == 0.0
            assert int((action_perm[ob_p["action"]] != ob_o["action"]).sum().item()) == 0
            x_o, r_o, _ = w_o.step(ob_o["action"])
            x_p, r_p, _ = w_p.step(ob_p["action"])


def test_minimal_brain_dead_tax_and_lesion_invariants() -> None:
    """Assert brain-dead zero logits, -0.05 metabolic tax tracking v_0*=-0.25, and 0.0% survivor lr shift."""
    cfg = make_world_config()
    p_dim, n_neu, a_dim = cfg.port_dim, 32, cfg.action_dim
    dev = torch.device("cpu")
    gen = torch.Generator(device="cpu").manual_seed(77)

    rg = make_norec8_init_center().unsqueeze(0).expand(2, NOREC8_DIM).clone()
    rg[:, 4] = math.log(5.0)  # gamma = 0.96 * 5/6 = 0.80 -> v_0* = -0.25
    rg[:, 5] = 2.0
    sb, pb = init_norec8_batch(raw_genomes=rg, birth_seeds=[1, 2], port_dim=p_dim, num_neurons=n_neu, action_dim=a_dim, device=dev)
    ob = _make_out_bufs(2, a_dim, dev)
    les_zero = torch.zeros((2, n_neu), dtype=torch.float32)
    x_rand = torch.randn((2, p_dim), generator=gen, dtype=torch.float32)
    const_r = torch.full((2,), -0.05, dtype=torch.float32)
    for t in range(cfg.total_ticks):
        step_minimal_pytorch(
            b_size=2, port_dim=p_dim, num_neurons=n_neu, action_dim=a_dim, t_step=t,
            plastic=True, use_gate=True, use_elig=False, use_ema=True, use_syn_v=True, single_w=False, deterministic=True,
            x_t=x_rand, prev_reward=const_r, gumbel_noise=None, lesion_mask=les_zero, state_bufs=sb, param_bufs=pb, out_bufs=ob,
        )
        assert float(ob["logits"].abs().max().item()) == 0.0
    assert sb["v_0"] is not None
    assert float((sb["v_0"] - (-0.25)).abs().max().item()) < 1e-4

    # 25% lesion leaves birth-fixed lr_mat identically invariant
    spec = COMPACT_ARM_BY_NAME["Compact_15_fixT"]
    rg_c = make_compact_init_center(spec)[None, :] + 0.3 * torch.randn((2, spec.dim), generator=gen, dtype=torch.float32)
    sb_c, pb_c = init_compact_batch(
        spec=spec, raw_genomes=rg_c, birth_seeds=[11, 12], port_dim=p_dim, num_neurons=n_neu, action_dim=a_dim, device=dev
    )
    lr_before = pb_c["lr_mat"].clone()
    les_25 = torch.ones((2, n_neu), dtype=torch.float32)
    les_25[:, : n_neu // 4] = 0.0
    step_minimal_pytorch(
        b_size=2, port_dim=p_dim, num_neurons=n_neu, action_dim=a_dim, t_step=0,
        plastic=True, use_gate=True, use_elig=False, use_ema=True, use_syn_v=True, single_w=False, deterministic=True,
        x_t=x_rand, prev_reward=const_r, gumbel_noise=None, lesion_mask=les_25, state_bufs=sb_c, param_bufs=pb_c, out_bufs=ob,
    )
    assert float((pb_c["lr_mat"] - lr_before).abs().max().item()) == 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for NVRTC kernel parity check")
def test_minimal_nvrtc_vs_pytorch_parity() -> None:
    """Assert pure-FP32 NVRTC kernel matches PyTorch reference (< 1e-5 early, < 1e-4 25-step) on CUDA."""
    prev_tf32_mm = torch.backends.cuda.matmul.allow_tf32
    prev_tf32_dn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        dev = torch.device("cuda")
        cfg = make_world_config()
        p_dim, n_neu, a_dim = cfg.port_dim, 64, cfg.action_dim
        gen = torch.Generator(device="cpu").manual_seed(55)
        gumbels = sample_gumbel_stream(25, 3, a_dim, seed=88, device=dev)

        for kind, with_lesion in (("Compact_15_fixT", False), ("NoRec_8_diag", True)):
            if kind == "NoRec_8_diag":
                rg = make_norec8_init_center()[None, :] + 0.4 * torch.randn((3, NOREC8_DIM), generator=gen, dtype=torch.float32)
                rg[:, 3] = 1.4
                sb_c, pb_c = init_norec8_batch(
                    raw_genomes=rg, birth_seeds=[1, 2, 3], port_dim=p_dim, num_neurons=n_neu, action_dim=a_dim, device=dev
                )
            else:
                spec = COMPACT_ARM_BY_NAME[kind]
                rg = make_compact_init_center(spec)[None, :] + 0.4 * torch.randn((3, spec.dim), generator=gen, dtype=torch.float32)
                sb_c, pb_c = init_compact_batch(
                    spec=spec, raw_genomes=rg, birth_seeds=[1, 2, 3], port_dim=p_dim, num_neurons=n_neu, action_dim=a_dim, device=dev
                )
            sb_p = {k: (None if v is None else v.clone()) for k, v in sb_c.items()}
            pb_p = {k: v.clone() for k, v in pb_c.items()}
            ob_c, ob_p = _make_out_bufs(3, a_dim, dev), _make_out_bufs(3, a_dim, dev)
            lesion = None
            if with_lesion:
                lesion = torch.ones((3, n_neu), dtype=torch.float32, device=dev)
                lesion[:, : n_neu // 4] = 0.0
            prev_r = torch.zeros((3,), dtype=torch.float32, device=dev)
            for t in range(25):
                xt = torch.randn((3, p_dim), generator=gen, dtype=torch.float32).to(dev)
                kw = dict(
                    b_size=3, port_dim=p_dim, num_neurons=n_neu, action_dim=a_dim, t_step=t,
                    plastic=True, use_gate=True, use_elig=False, use_ema=True, use_syn_v=True, single_w=False, deterministic=False,
                    x_t=xt, prev_reward=prev_r, gumbel_noise=gumbels[t], lesion_mask=lesion,
                )
                minimal_nvrtc_step(**kw, state_bufs=sb_c, param_bufs=pb_c, out_bufs=ob_c)
                step_minimal_pytorch(**kw, state_bufs=sb_p, param_bufs=pb_p, out_bufs=ob_p)
                assert int((ob_c["action"] != ob_p["action"]).sum().item()) == 0
                dl = float((ob_c["logits"] - ob_p["logits"]).abs().max().item())
                dv = float((ob_c["value"] - ob_p["value"]).abs().max().item())
                assert sb_c["W_d"] is not None and sb_p["W_d"] is not None
                dw = float((sb_c["W_d"] - sb_p["W_d"]).abs().max().item())
                if t <= 2:
                    assert max(dl, dv, dw) < 1e-5
                assert max(dl, dv) < 1e-4 and dw < 5e-4
                prev_r = torch.randn((3,), generator=gen, dtype=torch.float32).to(dev)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32_mm
        torch.backends.cudnn.allow_tf32 = prev_tf32_dn


def test_minimal_zero_banned_tokens_and_evidence_json_finite() -> None:
    """Assert zero banned-crutch tokens across all minimal_*.py modules and finite archived evidence JSONs."""
    banned_pat = re.compile(
        "|".join(
            [
                r"0\.005",
                r"0\.018",
                "r_" + "avg",
                "h_" + "pre",
                "v_" + "pre",
                "b_" + "m",
                "q_bias_" + "lr",
                "h_norm_" + "eps",
                "inv_norm_" + "bvv",
                r"torch\.float64",
            ]
        )
    )
    src_dir = REPO_ROOT / "experiments" / "genomic_agent"
    for mod in (
        "minimal_cuda_kernel.py",
        "minimal_ablation_study.py",
        "minimal_compact_study.py",
        "minimal_floor_study.py",
    ):
        txt = (src_dir / mod).read_text(encoding="utf-8")
        assert banned_pat.search(txt) is None, f"Banned token leaked in {mod}"

    ev_dir = REPO_ROOT / "docs" / "evidence" / "minimal-graph-v1"
    for fn in (
        "minimal_subtraction_study_20seed.json",
        "minimal_compact_study_20seed.json",
        "minimal_floor_study_20seed.json",
    ):
        fpath = ev_dir / fn
        assert fpath.is_file(), f"Missing archived evidence JSON: {fpath}"
        _assert_finite_json(json.loads(fpath.read_text(encoding="utf-8")))
