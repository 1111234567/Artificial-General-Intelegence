"""Offline CPU unit tests for 18D asymmetric 3D laminar decoding, Speciated SHADE, and dynamic dev isolation."""

from __future__ import annotations

import pytest
import torch

from experiments.genomic_agent.highres_fluid_genetics import (
    GENOME_DIM,
    KEY_CONTROL_METRICS,
    PROBE_METRICS,
    VAL_DEV_SEEDS,
    aggregate_seed_job_results,
    apply_shade_selection_step,
    build_dynamic_dev_stream,
    decode_decoupled_3d_genome,
    dynamic_dev_seeds,
    generate_shade_offspring,
    genome_to_phenotype_vec,
    make_decoupled_3d_init_center,
    speciate_population,
    update_shade_memory,
)
from experiments.genomic_agent.laminar_fluid_kernel import (
    init_laminar_fluid_batch,
    permute_laminar_state_and_params,
    rollout_laminar_pytorch,
)
from experiments.genomic_agent.readout_free_probe import RotatingSubspace4ClassConfig, RotatingSubspace4ClassWorld
from experiments.genomic_agent.spatial_local_probe import StructuredRevisitConfig, StructuredRevisitWorld
from experiments.genomic_agent.world import DEV_WORLD_SEEDS, EVAL_WORLD_SEEDS


def test_18d_laminar_decoupled_bijection_and_extreme_finiteness() -> None:
    """Assert 18D laminar dimension, absent removed keys, signed knobs/drive identities, and +/-20 finiteness."""
    assert GENOME_DIM == 18
    rng = torch.Generator(device="cpu").manual_seed(42)
    c0 = make_decoupled_3d_init_center()
    assert c0.shape == (18,)
    raw = c0[None, :] + 1.5 * torch.randn((40, GENOME_DIM), generator=rng, dtype=torch.float32)
    raw[:3, 11] = torch.tensor([2.0, 0.0, -1.5], dtype=torch.float32)  # beta_neg in R
    raw[:3, 15] = torch.tensor([2.5, 0.0, -2.5], dtype=torch.float32)  # c_f_pos_ss in R
    raw[:3, 16] = torch.tensor([1.5, 0.0, -1.5], dtype=torch.float32)  # c_f_neg_ss in R
    raw[:3, 17] = torch.tensor([1.2, 0.0, -1.2], dtype=torch.float32)  # c_alpha in R
    dec = decode_decoupled_3d_genome(raw)
    d_f = dec["d_ticks"].to(torch.float32)

    for removed_key in ("l_field", "lam_bar", "lam_bar_trial", "cov_mix", "r_floor", "c_p", "c_p_ss", "c_dam", "c_rho"):
        assert removed_key not in dec

    assert torch.allclose(dec["w_scale"] * torch.tanh(dec["z_init_std"]), dec["sigma_w0"], atol=1e-5, rtol=1e-5)
    assert torch.allclose(dec["eta_w"] * dec["w_scale"], dec["lr_abs"], atol=1e-5, rtol=1e-5)
    assert torch.allclose(d_f * dec["eta_th"], dec["eta_th_trial"], atol=1e-6, rtol=1e-6)

    lth_c = dec["lam_th_trial"].clamp(1e-6, 1.0 - 1e-6)
    lc_c = dec["lam_c_trial"].clamp(1e-6, 1.0 - 1e-6)
    le_c = dec["lam_e_trial"].clamp(1e-6, 1.0 - 1e-6)
    assert torch.allclose((1.0 - dec["lam_th"]).pow(d_f), 1.0 - lth_c, atol=1e-5, rtol=1e-5)
    assert torch.allclose((1.0 - dec["lam_c"]).pow(d_f), 1.0 - lc_c, atol=1e-5, rtol=1e-5)
    assert torch.allclose((1.0 - dec["lam_e"]).pow(d_f), 1.0 - le_c, atol=1e-5, rtol=1e-5)

    assert torch.allclose(dec["beta_neg"][:3], torch.tensor([2.0, 0.0, -1.5]), atol=1e-6)
    assert torch.allclose(dec["c_f_pos"] / dec["nu"], dec["c_f_pos_ss"], atol=1e-5, rtol=1e-5)
    assert torch.allclose(dec["c_f_neg"] / dec["nu"], dec["c_f_neg_ss"], atol=1e-5, rtol=1e-5)
    assert float(dec["c_f_pos"][0].item()) > 0.0 and float(dec["c_f_pos"][1].item()) == 0.0 and float(dec["c_f_pos"][2].item()) < 0.0
    assert float(dec["c_f_neg"][0].item()) > 0.0 and float(dec["c_f_neg"][1].item()) == 0.0 and float(dec["c_f_neg"][2].item()) < 0.0
    assert float(dec["c_alpha"][0].item()) > 0.0 and float(dec["c_alpha"][1].item()) == 0.0 and float(dec["c_alpha"][2].item()) < 0.0

    # Extreme +/-20 logits remain strictly finite (overflow-free decoding & phenotype mapping)
    ext = torch.cat([c0[None, :] + 20.0, c0[None, :] - 20.0], dim=0)
    ext_dec = decode_decoupled_3d_genome(ext)
    for v in ext_dec.values():
        assert bool(torch.isfinite(v).all().item())
    ph = genome_to_phenotype_vec(ext)
    assert ph.shape == (2, 18)
    assert bool(torch.isfinite(ph).all().item())


def test_phenotype_speciation_saturation_invariance() -> None:
    """Assert saturated `sigmoid` logits remain clustered in phenotype distance rather than creating orphan singletons."""
    c0 = make_decoupled_3d_init_center()
    g_a = c0.clone()
    g_b = c0.clone()
    # Saturate all 7 (0, 1) rate genes well into sigmoid tails (+6 vs +40):
    # lam_u(2), lam_th_trial(5), lam_c_trial(9), lam_e_trial(10), lam_r(12), nu(13), mu_visc(14)
    for idx in (2, 5, 9, 10, 12, 13, 14):
        g_a[idx] = 6.0
        g_b[idx] = 40.0
    ph = genome_to_phenotype_vec(torch.stack([g_a, g_b], dim=0))
    dist_pheno = float(torch.norm(ph[0] - ph[1], p=2).item())
    dist_raw = float(torch.norm(g_a - g_b, p=2).item())
    assert dist_raw > 80.0
    assert dist_pheno < 1e-2

    rng = torch.Generator(device="cpu").manual_seed(7)
    pop = torch.stack([g_a, g_b] + [c0 + 0.5 * torch.randn((GENOME_DIM,), generator=rng) for _ in range(14)], dim=0)
    scores = torch.linspace(1.0, 0.0, pop.shape[0])
    species, _ = speciate_population(genome_to_phenotype_vec(pop), scores, compat_thresh=1.2)
    sp_0 = [si for si, sp in enumerate(species) if 0 in sp][0]
    sp_1 = [si for si, sp in enumerate(species) if 1 in sp][0]
    assert sp_0 == sp_1


def test_dynamic_dev_stream_bit_exact_and_disjoint_guard() -> None:
    """Verify dynamic seeds never touch `VAL_DEV`/`EVAL` and vectorized builder is bit-exact against `step()`."""
    seen: set[int] = set()
    for s in (0, 1):
        for g in range(61):
            ds = dynamic_dev_seeds(s, g, 4)
            assert len(ds) == 4
            assert seen.isdisjoint(ds)
            seen.update(ds)
    assert seen.isdisjoint(EVAL_WORLD_SEEDS)
    assert seen.isdisjoint(VAL_DEV_SEEDS)
    assert seen.isdisjoint(DEV_WORLD_SEEDS)
    assert set(VAL_DEV_SEEDS).isdisjoint(EVAL_WORLD_SEEDS)

    with pytest.raises(ValueError):
        build_dynamic_dev_stream("mirror_b4", [EVAL_WORLD_SEEDS[0], EVAL_WORLD_SEEDS[1]], split="dev", device=torch.device("cpu"))

    for wtag in ("mirror_b4", "mirror_s_long"):
        seeds = dynamic_dev_seeds(0, 3, 2)
        stream = build_dynamic_dev_stream(wtag, seeds, split="dev", device=torch.device("cpu"))
        if wtag == "mirror_b4":
            ref = RotatingSubspace4ClassWorld(seeds, split="dev", config=RotatingSubspace4ClassConfig(era_lengths=(1200, 1200, 1200)), device="cpu")
        else:
            ref = StructuredRevisitWorld(seeds, split="dev", config=StructuredRevisitConfig(era_lengths=(1200, 1200, 1200)), device="cpu")
        x_obs = ref.reset()
        for t in range(ref.total_ticks):
            assert float((stream.obs_unit[t] - x_obs).abs().max().item()) == 0.0
            opt_act = stream.target_unit[t]
            x_obs, _, info = ref.step(opt_act if t % 2 == 0 else (opt_act + 1) % 4)
            expected_hit = (t % 2 == 0)
            assert bool((info["is_hit"] == expected_hit).all().item())

        # Verify extended era_len=2400 (T=7200) era bounds & Era 0/1/2 boundary exactness
        stream_ext = build_dynamic_dev_stream(wtag, seeds, split="dev", era_len=2400, device=torch.device("cpu"))
        assert stream_ext.total_ticks == 7200
        assert stream_ext.world_ref.era_bounds == (0, 2400, 4800, 7200)
        if wtag == "mirror_b4":
            ref_ext = RotatingSubspace4ClassWorld(seeds, split="dev", config=RotatingSubspace4ClassConfig(era_lengths=(2400, 2400, 2400)), device="cpu")
        else:
            ref_ext = StructuredRevisitWorld(seeds, split="dev", config=StructuredRevisitConfig(era_lengths=(2400, 2400, 2400)), device="cpu")
        x_ext = ref_ext.reset()
        for t in range(ref_ext.total_ticks):
            if t in (0, 2399, 2400, 2401, 4799, 4800, 4801, 7199):
                assert float((stream_ext.obs_unit[t] - x_ext).abs().max().item()) == 0.0
            opt_act = stream_ext.target_unit[t]
            x_ext, _, info_ext = ref_ext.step(opt_act if t % 3 == 0 else (opt_act + 1) % 4)
            if t in (0, 2399, 2400, 2401, 4799, 4800, 4801, 7199):
                assert bool((info_ext["is_hit"] == (t % 3 == 0)).all().item())


def test_speciated_shade_coupled_rosenbrock_convergence() -> None:
    """Confirm Speciated SHADE reliably climbs a strongly coupled narrow banana valley across 45 generations."""
    rng = torch.Generator(device="cpu").manual_seed(123)
    dim = GENOME_DIM
    n_pop = 48
    target = torch.zeros((dim,), dtype=torch.float32)

    def _coupled_fitness(x: torch.Tensor) -> torch.Tensor:
        d = x - target[None, :]
        terms = 5.0 * (d[:, 1:] - d[:, :-1] ** 2) ** 2 + (1.0 - d[:, :-1]) ** 2
        return -terms.sum(dim=-1)

    pop = 1.2 * torch.randn((n_pop, dim), generator=rng, dtype=torch.float32)
    scores = _coupled_fitness(pop)
    init_best = float(scores.max().item())
    phenos = torch.tanh(0.5 * pop)
    species, thresh = speciate_population(phenos, scores, compat_thresh=1.0)
    archive: list[tuple[torch.Tensor, torch.Tensor]] = []
    mem_f = torch.full((6,), 0.5, dtype=torch.float32)
    mem_cr = torch.full((6,), 0.7, dtype=torch.float32)
    mem_ptr = 0

    for _ in range(45):
        off, f_u, cr_u = generate_shade_offspring(
            pop=pop, phenos=phenos, scores=scores, species=species, archive=archive,
            mem_f=mem_f, mem_cr=mem_cr, compat_thresh=thresh, rng=rng,
        )
        o_sc = _coupled_fitness(off)
        phenos, species, thresh, archive, mem_f, mem_cr, mem_ptr, _ = apply_shade_selection_step(
            pop=pop,
            offspring=off,
            phenos=phenos,
            ema_scores=scores.clone(),
            p_scores=scores,
            o_scores=o_sc,
            f_used=f_u,
            cr_used=cr_u,
            archive=archive,
            mem_f=mem_f,
            mem_cr=mem_cr,
            mem_ptr=mem_ptr,
            compat_thresh=thresh,
            hof=[],
            gen_idx=1,
            rng=rng,
            pheno_fn=lambda x: torch.tanh(0.5 * x),
        )

    final_best = float(scores.max().item())
    assert final_best > init_best + 50.0
    assert final_best > -45.0


def test_shade_lethal_guard_archive_and_migrant_safety() -> None:
    """Verify lethal sentinels never poison EMA or archive, and migrant block grafts never pollute M_F."""
    rng = torch.Generator(device="cpu").manual_seed(99)
    n_pop = 4
    pop = torch.arange(n_pop * GENOME_DIM, dtype=torch.float32).reshape(n_pop, GENOME_DIM) * 0.1
    orig_pop = pop.clone()
    offspring = pop + 0.5
    phenos = torch.tanh(0.2 * pop)
    ema_scores = torch.tensor([-1e6, -0.25, -1e6, -0.50], dtype=torch.float32)
    p_scores = torch.tensor([-0.35, -1e6, -1e6, -0.50], dtype=torch.float32)
    o_scores = torch.tensor([-0.30, -1e6, -0.40, -0.35], dtype=torch.float32)
    f_used = torch.tensor([0.80, 0.80, 0.80, -1.0], dtype=torch.float32)
    cr_used = torch.tensor([0.90, 0.90, 0.90, 0.95], dtype=torch.float32)

    archive: list[tuple[torch.Tensor, torch.Tensor]] = []
    hof: list[tuple[float, torch.Tensor]] = [(-0.30, offspring[0].clone())]
    mem_f = torch.full((6,), 0.40, dtype=torch.float32)
    mem_cr = torch.full((6,), 0.40, dtype=torch.float32)

    _, sp, _, archive, mem_f_new, mem_cr_new, mem_ptr, hof_new = apply_shade_selection_step(
        pop=pop, offspring=offspring, phenos=phenos, ema_scores=ema_scores,
        p_scores=p_scores, o_scores=o_scores, f_used=f_used, cr_used=cr_used,
        archive=archive, mem_f=mem_f, mem_cr=mem_cr, mem_ptr=0, compat_thresh=1.0,
        hof=hof, gen_idx=8, rng=rng,
    )
    assert abs(float(ema_scores[0].item()) - (-0.30)) < 1e-5
    assert float(ema_scores[1].item()) == -1e6
    assert abs(float(ema_scores[2].item()) - (-0.40)) < 1e-5
    assert len(archive) == 2
    assert torch.allclose(archive[0][0], orig_pop[0])
    assert torch.allclose(archive[1][0], orig_pop[3])
    assert abs(float(mem_f_new[0].item()) - 0.80) < 1e-5
    assert float(mem_cr_new[0].item()) > 0.90
    assert len(hof_new) == 1
    assert mem_ptr == 1
    assert sum(len(s) for s in sp) == n_pop


def test_laminar_signed_drive_and_flow_speed_learning_semantics() -> None:
    """Verify (+/0/-) laminar push/damp semantics for both active & inhibited nodes, ||v||=0 weight freeze, and bipolar inhibitory strengthening."""
    cpu = torch.device("cpu")
    p_dim, n_mid, a_dim = 8, 32, 4
    obs = torch.ones((1, 1, p_dim), dtype=torch.float32)
    tgt = torch.zeros((1, 1), dtype=torch.int32)
    rdy = torch.ones((1, 1), dtype=torch.uint8)

    # 1a. Positive excitation c_f_pos: (+) pushes from rest, (0) & (-) stay 0 from rest;
    #     from pre-existing velocity (+0.5, 0, 0), (-) damps ||v|| relative to (0) without flipping direction.
    obs_exp = obs.expand(1, 3, p_dim).contiguous()
    tgt_exp = tgt.expand(1, 3).contiguous()
    rdy_exp = rdy.expand(1, 3).contiguous()
    for init_vx, mode in ((0.0, "rest"), (0.5, "flow")):
        sb, pb = init_laminar_fluid_batch(
            b_size=3, port_dim=p_dim, n_mid=n_mid, action_dim=a_dim, birth_seeds=[501, 501, 501],
            device=cpu, z_init_std=1.0, lam_u=1.0, eta_th=0.0, l_syn=0.8, nu=0.2,
            c_f_pos=torch.tensor([1.5, 0.0, -2.5]), c_f_neg=0.0, c_alpha=0.0, d_ticks=1,
        )
        # Ensure strong positive u on all tissue nodes so hp > 0, hn == 0
        sb["W_T"].abs_()
        sb["vel_x"].fill_(init_vx)
        rollout_laminar_pytorch(
            b_size=3, k_start=0, k_end=1, plastic=False, omit_sensory=False,
            r_hit=1.0, r_miss=-1.0, r_off=0.0, obs_unit=obs_exp, tgt_unit=tgt_exp, rdy_unit=rdy_exp,
            shuffled_rewards=None, state_bufs=sb, param_bufs=pb,
        )
        vn = torch.sqrt(sb["vel_x"] ** 2 + sb["vel_y"] ** 2 + sb["vel_z"] ** 2)
        if mode == "rest":
            assert float(vn[0].max().item()) > 0.0
            assert float(vn[1].max().item()) == 0.0
            assert float(vn[2].max().item()) == 0.0
        else:
            # No sign flip & strict damping strictly where active hp > 0 (silent nodes remain undamped)
            assert bool((sb["vel_x"][2] > 0.0).all().item())
            act_m = sb["h"][2] > 0.0
            assert bool(act_m.any().item())
            assert bool((vn[2][act_m] < vn[1][act_m]).all().item())
            if bool((~act_m).any().item()):
                assert torch.allclose(vn[2][~act_m], vn[1][~act_m], atol=1e-6)

    # 1b. Inhibited nodes c_f_neg: (+) pushes inhibited nodes from rest, (-) damps existing flow cleanly.
    for init_vx, mode in ((0.0, "rest"), (0.5, "flow")):
        sb_n, pb_n = init_laminar_fluid_batch(
            b_size=3, port_dim=p_dim, n_mid=n_mid, action_dim=a_dim, birth_seeds=[501, 501, 501],
            device=cpu, z_init_std=1.0, lam_u=1.0, eta_th=0.0, l_syn=0.8, nu=0.2,
            c_f_pos=0.0, c_f_neg=torch.tensor([1.5, 0.0, -2.5]), c_alpha=0.0, d_ticks=1,
        )
        sb_n["W_T"].abs_().neg_()
        sb_n["theta"].fill_(-0.5)  # force u_eff < 0 => hp == 0, hn > 0 everywhere
        sb_n["vel_x"].fill_(init_vx)
        rollout_laminar_pytorch(
            b_size=3, k_start=0, k_end=1, plastic=False, omit_sensory=False,
            r_hit=1.0, r_miss=-1.0, r_off=0.0, obs_unit=obs_exp, tgt_unit=tgt_exp, rdy_unit=rdy_exp,
            shuffled_rewards=None, state_bufs=sb_n, param_bufs=pb_n,
        )
        vn_n = torch.sqrt(sb_n["vel_x"] ** 2 + sb_n["vel_y"] ** 2 + sb_n["vel_z"] ** 2)
        assert float(sb_n["h"].max().item()) == 0.0
        if mode == "rest":
            assert float(vn_n[0].max().item()) > 0.0
            assert float(vn_n[1].max().item()) == 0.0
            assert float(vn_n[2].max().item()) == 0.0
        else:
            assert bool((sb_n["vel_x"][2] > 0.0).all().item())
            assert bool((vn_n[2] < vn_n[1]).all().item())

    # 2. Flow speed gates learning: ||v|| == 0 strictly freezes W, while ||v|| > 0 allows learning.
    sb_frz, pb_frz = init_laminar_fluid_batch(
        b_size=2, port_dim=p_dim, n_mid=n_mid, action_dim=a_dim, birth_seeds=[601, 601],
        device=cpu, z_init_std=0.8, lam_u=1.0, lam_e=0.8, eta_w=0.5, w_scale=4.0,
        l_syn=0.8, nu=0.2, c_f_pos=torch.tensor([0.0, 2.0]), c_f_neg=0.0, d_ticks=1,
    )
    sb_frz["W_T"].abs_()
    w_before = sb_frz["W_T"].clone()
    rollout_laminar_pytorch(
        b_size=2, k_start=0, k_end=1, plastic=True, omit_sensory=False,
        r_hit=1.0, r_miss=-1.0, r_off=0.0,
        obs_unit=obs.expand(1, 2, p_dim).contiguous(), tgt_unit=tgt.expand(1, 2).contiguous(),
        rdy_unit=rdy.expand(1, 2).contiguous(), shuffled_rewards=None, state_bufs=sb_frz, param_bufs=pb_frz,
    )
    assert float((sb_frz["W_T"][0] - w_before[0]).abs().max().item()) == 0.0
    assert float((sb_frz["W_T"][1] - w_before[1]).abs().max().item()) > 0.0

    # 3. Bipolar inhibitory strengthening: suppressed dead-end node (h=0, tu<0) bathed in ambient laminar flow
    #    under positive global reward delta > 0 makes its negative incoming sensory weights strictly more negative.
    sb_inh, pb_inh = init_laminar_fluid_batch(
        b_size=1, port_dim=p_dim, n_mid=n_mid, action_dim=a_dim, birth_seeds=[701],
        device=cpu, z_init_std=0.6, lam_u=1.0, lam_e=0.9, eta_w=0.6, w_scale=5.0, eta_th=0.0,
        l_syn=0.8, nu=0.0, c_f_pos=0.0, c_f_neg=0.0, c_alpha=0.0, d_ticks=1,
    )
    sb_inh["vel_x"].fill_(1.0)
    sb_inh["theta"].fill_(-2.0)  # drive internal nodes & motor nodes subthreshold (tu < 0 => hp = 0)
    # Force action 0 to be argmax at commit so r_env = +1.0 (delta = +1.0 > 0)
    sb_inh["theta"][0, n_mid] = 1.0
    sb_inh["W_T"].abs_().neg_()
    w_inh_before = sb_inh["W_T"].clone()
    syn_nb = pb_inh["syn_nb_uT"][0].transpose(0, 1)  # (N_tis, 32)
    # Pick a sensory-fed mid node (inhibited, h == 0)
    mid_sens_mask = (syn_nb[:n_mid] < p_dim).transpose(0, 1)  # (32, n_mid)
    assert bool(mid_sens_mask.any().item())

    rollout_laminar_pytorch(
        b_size=1, k_start=0, k_end=1, plastic=True, omit_sensory=False,
        r_hit=1.0, r_miss=-1.0, r_off=0.0, obs_unit=obs, tgt_unit=tgt, rdy_unit=rdy,
        shuffled_rewards=None, state_bufs=sb_inh, param_bufs=pb_inh,
    )
    assert float(sb_inh["h"][0, :n_mid].max().item()) == 0.0
    delta_sens_w = (sb_inh["W_T"][0, :, :n_mid] - w_inh_before[0, :, :n_mid])[mid_sens_mask]
    assert bool((delta_sens_w < 0.0).all().item())  # negative weights strengthened (more negative -> larger |W|)


def test_laminar_cpu_dual_perm_equivariance() -> None:
    """Assert simultaneous `(S + M)` permutation equivariance on CPU PyTorch laminar rollouts."""
    cpu = torch.device("cpu")
    gen = torch.Generator(device="cpu").manual_seed(1234)
    p_dim, n_mid, a_dim = 8, 64, 4

    pp = torch.randperm(p_dim, generator=gen)
    ap = torch.randperm(a_dim, generator=gen)
    inv_ap = torch.argsort(ap)
    obs = (torch.randint(0, 2, (4, 1, p_dim), generator=gen) * 2 - 1).to(torch.float32)
    tgt = torch.randint(0, a_dim, (4, 1), generator=gen, dtype=torch.int32)
    rdy = torch.ones((4, 1), dtype=torch.uint8)
    obs_perm = obs[:, :, pp].contiguous()
    tgt_perm = inv_ap[tgt.long()].to(torch.int32).contiguous()

    sb, pb = init_laminar_fluid_batch(
        b_size=2,
        port_dim=p_dim,
        n_mid=n_mid,
        action_dim=a_dim,
        birth_seeds=[101, 102],
        device=cpu,
        l_syn=0.55,
        z_init_std=1.2,
        lam_c=torch.tensor([0.7, 0.4]),
        lam_e=torch.tensor([0.2, 0.5]),
        lam_th=torch.tensor([0.05, 0.01]),
        beta_neg=torch.tensor([1.3, -0.4]),
        mu_visc=torch.tensor([0.2, 0.85]),
        c_f_pos=torch.tensor([1.4, -0.8]),
        c_f_neg=torch.tensor([-0.6, 1.1]),
        c_alpha=torch.tensor([-0.7, 0.9]),
        d_ticks=torch.tensor([4, 5], dtype=torch.int32),
    )
    assert int(pb["s_to_m_shortcuts"]) == 0
    sb_p, pb_p = permute_laminar_state_and_params(sb, pb, port_perm=pp, action_perm=ap)

    ht_a = torch.zeros((4, 2), dtype=torch.uint8)
    ht_b = torch.zeros((4, 2), dtype=torch.uint8)
    rollout_laminar_pytorch(
        b_size=2, k_start=0, k_end=4, plastic=True, omit_sensory=False,
        r_hit=1.0, r_miss=-1.0, r_off=0.0, obs_unit=obs, tgt_unit=tgt, rdy_unit=rdy,
        shuffled_rewards=None, state_bufs=sb, param_bufs=pb, rec_ht=ht_a,
    )
    rollout_laminar_pytorch(
        b_size=2, k_start=0, k_end=4, plastic=True, omit_sensory=False,
        r_hit=1.0, r_miss=-1.0, r_off=0.0, obs_unit=obs_perm, tgt_unit=tgt_perm, rdy_unit=rdy,
        shuffled_rewards=None, state_bufs=sb_p, param_bufs=pb_p, rec_ht=ht_b,
    )
    tis_perm = torch.cat([torch.arange(n_mid, dtype=torch.long), n_mid + ap], dim=0)
    assert float((sb["u"][:, tis_perm] - sb_p["u"]).abs().max().item()) < 1e-6
    assert float((sb["W_T"][:, :, tis_perm] - sb_p["W_T"]).abs().max().item()) < 1e-6
    for vk in ("vel_x", "vel_y", "vel_z"):
        assert float((sb[vk][:, tis_perm] - sb_p[vk]).abs().max().item()) < 1e-6
    assert int((ht_a != ht_b).sum().item()) == 0
    assert float((sb["reward_sum"] - sb_p["reward_sum"]).abs().max().item()) < 1e-6


def test_18d_unlocked_physics_knobs_semantics() -> None:
    """Verify unlocked 18D knobs (`lam_th`, `lam_c!=lam_e`, `mu_visc`, `beta_neg`, signed `c_alpha`) obey exact CPU semantics."""
    cpu = torch.device("cpu")
    p_dim, n_mid, a_dim = 8, 32, 4
    obs1 = torch.ones((1, 1, p_dim), dtype=torch.float32)
    tgt1 = torch.zeros((1, 1), dtype=torch.int32)
    rdy1 = torch.ones((1, 1), dtype=torch.uint8)

    # 1. Independent `lam_th` decays theta cleanly even when `eta_th == 0`
    sb_th, pb_th = init_laminar_fluid_batch(
        b_size=2, port_dim=p_dim, n_mid=n_mid, action_dim=a_dim, birth_seeds=[801, 801],
        device=cpu, eta_th=0.0, lam_th=torch.tensor([0.0, 0.25]), d_ticks=1,
    )
    sb_th["theta"].fill_(1.0)
    rollout_laminar_pytorch(
        b_size=2, k_start=0, k_end=1, plastic=False, omit_sensory=True,
        r_hit=1.0, r_miss=-1.0, r_off=0.0,
        obs_unit=obs1.expand(1, 2, p_dim).contiguous(), tgt_unit=tgt1.expand(1, 2).contiguous(),
        rdy_unit=rdy1.expand(1, 2).contiguous(), shuffled_rewards=None, state_bufs=sb_th, param_bufs=pb_th,
    )
    assert torch.allclose(sb_th["theta"][0], torch.ones_like(sb_th["theta"][0]), atol=1e-6)
    assert torch.allclose(sb_th["theta"][1], torch.full_like(sb_th["theta"][1], 0.75), atol=1e-6)

    # 2. Decoupled `lam_c != lam_e` yields distinct fast vs slow eligibility trace magnitudes
    sb_ce, pb_ce = init_laminar_fluid_batch(
        b_size=2, port_dim=p_dim, n_mid=n_mid, action_dim=a_dim, birth_seeds=[802, 802],
        device=cpu, z_init_std=1.0, lam_u=1.0, lam_c=torch.tensor([0.9, 0.2]), lam_e=0.4,
        eta_w=0.0, c_alpha=0.0, d_ticks=1,
    )
    sb_ce["W_T"].abs_()
    rollout_laminar_pytorch(
        b_size=2, k_start=0, k_end=1, plastic=True, omit_sensory=False,
        r_hit=1.0, r_miss=-1.0, r_off=0.0,
        obs_unit=obs1.expand(1, 2, p_dim).contiguous(), tgt_unit=tgt1.expand(1, 2).contiguous(),
        rdy_unit=rdy1.expand(1, 2).contiguous(), shuffled_rewards=None, state_bufs=sb_ce, param_bufs=pb_ce,
    )
    c0_abs = float(sb_ce["ce_mat_T"][0, :, :, 0].abs().max().item())
    c1_abs = float(sb_ce["ce_mat_T"][1, :, :, 0].abs().max().item())
    e0_abs = float(sb_ce["ce_mat_T"][0, :, :, 1].abs().max().item())
    e1_abs = float(sb_ce["ce_mat_T"][1, :, :, 1].abs().max().item())
    assert c0_abs > c1_abs * 3.0 and e0_abs > e1_abs * 3.0

    # 3. `mu_visc` controls neighbor mixing vs pure self-inertia (mu_visc=0 preserves non-uniform self flow, mu_visc=1 mixes fully)
    sb_mu, pb_mu = init_laminar_fluid_batch(
        b_size=2, port_dim=p_dim, n_mid=n_mid, action_dim=a_dim, birth_seeds=[803, 803],
        device=cpu, nu=0.0, mu_visc=torch.tensor([0.0, 1.0]), c_f_pos=0.0, c_f_neg=0.0, d_ticks=1,
    )
    vx_pattern = torch.linspace(0.0, 1.0, n_mid + a_dim)
    sb_mu["vel_x"][:] = vx_pattern[None, :]
    rollout_laminar_pytorch(
        b_size=2, k_start=0, k_end=1, plastic=False, omit_sensory=True,
        r_hit=1.0, r_miss=-1.0, r_off=0.0,
        obs_unit=obs1.expand(1, 2, p_dim).contiguous(), tgt_unit=tgt1.expand(1, 2).contiguous(),
        rdy_unit=rdy1.expand(1, 2).contiguous(), shuffled_rewards=None, state_bufs=sb_mu, param_bufs=pb_mu,
    )
    assert torch.allclose(sb_mu["vel_x"][0], vx_pattern, atol=1e-6)
    assert float((sb_mu["vel_x"][1] - vx_pattern).abs().max().item()) > 0.05

    # 4. `beta_neg` gates inhibitory dead-end credit assignment (`beta_neg=0` leaves negative weights untouched)
    sb_bn, pb_bn = init_laminar_fluid_batch(
        b_size=2, port_dim=p_dim, n_mid=n_mid, action_dim=a_dim, birth_seeds=[804, 804],
        device=cpu, z_init_std=0.6, lam_u=1.0, lam_c=0.9, lam_e=0.9, eta_w=0.6, w_scale=5.0,
        beta_neg=torch.tensor([0.0, 1.0]), eta_th=0.0, l_syn=0.8, nu=0.0, c_f_pos=0.0, c_f_neg=0.0, c_alpha=0.0, d_ticks=1,
    )
    sb_bn["vel_x"].fill_(1.0)
    sb_bn["theta"].fill_(-2.0)
    sb_bn["theta"][:, n_mid] = 1.0  # force hit (delta = +1)
    sb_bn["W_T"].abs_().neg_()
    w_bn_before = sb_bn["W_T"].clone()
    mid_sens_mask = (pb_bn["syn_nb_uT"][0].transpose(0, 1)[:n_mid] < p_dim).transpose(0, 1)
    rollout_laminar_pytorch(
        b_size=2, k_start=0, k_end=1, plastic=True, omit_sensory=False,
        r_hit=1.0, r_miss=-1.0, r_off=0.0,
        obs_unit=obs1.expand(1, 2, p_dim).contiguous(), tgt_unit=tgt1.expand(1, 2).contiguous(),
        rdy_unit=rdy1.expand(1, 2).contiguous(), shuffled_rewards=None, state_bufs=sb_bn, param_bufs=pb_bn,
    )
    assert float((sb_bn["W_T"][0, :, :n_mid] - w_bn_before[0, :, :n_mid]).abs().max().item()) == 0.0
    assert bool(((sb_bn["W_T"][1, :, :n_mid] - w_bn_before[1, :, :n_mid])[mid_sens_mask] < 0.0).all().item())

    # 5. Unconstrained signed `c_alpha` reverses directional gating contrast around `0.0`
    sb_ca, pb_ca = init_laminar_fluid_batch(
        b_size=3, port_dim=p_dim, n_mid=n_mid, action_dim=a_dim, birth_seeds=[805, 805, 805],
        device=cpu, z_init_std=1.0, lam_u=1.0, l_syn=0.8, c_alpha=torch.tensor([-2.0, 0.0, 2.0]), d_ticks=1,
    )
    sb_ca["W_T"].abs_()
    sb_ca["vel_x"].fill_(1.0)
    rollout_laminar_pytorch(
        b_size=3, k_start=0, k_end=1, plastic=False, omit_sensory=False,
        r_hit=1.0, r_miss=-1.0, r_off=0.0,
        obs_unit=obs1.expand(1, 3, p_dim).contiguous(), tgt_unit=tgt1.expand(1, 3).contiguous(),
        rdy_unit=rdy1.expand(1, 3).contiguous(), shuffled_rewards=None, state_bufs=sb_ca, param_bufs=pb_ca,
    )
    u_neg, u_zero, u_pos = float(sb_ca["u"][0, 0].item()), float(sb_ca["u"][1, 0].item()), float(sb_ca["u"][2, 0].item())
    assert u_neg != u_zero and u_pos != u_zero
    assert (u_neg - u_zero) * (u_pos - u_zero) < 0.0


def test_aggregate_seed_job_results_schema() -> None:
    """Verify dual-GPU LPT seed-job aggregator emits complete schema with CI95, controls, and canonical 1200 metrics."""
    mock_eval_rows = [
        {m: 0.35 + 0.01 * (wi % 3) for m in PROBE_METRICS} for wi in range(20)
    ]
    mock_ctrl_rows = {
        ctrl: [{m: 0.25 for m in KEY_CONTROL_METRICS} for _ in range(20)]
        for ctrl in ("no_plasticity", "shuffled_reward", "omit_sensory", "tax_neg005", "random_rewire")
    }
    mock_jobs = [
        {
            "world_tag": wtag,
            "train_seed": s,
            "era_len": 2400,
            "worker_gpu": f"MockGPU-{s}",
            "job_wall_sec": 120.5 + s,
            "genome": [0.0] * GENOME_DIM,
            "decoded_genome": {"seed": s, "d_ticks": 20},
            "tlog": {"train_sec": 110.0, "final_val_dev_score": -0.2},
            "eval_per_world": mock_eval_rows,
            "eval_seed_mean": {m: 0.36 for m in PROBE_METRICS},
            "diagnostics": {"d_ticks_mean": 20.0, "v_norm": 0.1},
            "canon1200_per_world": mock_eval_rows,
            "canon1200_seed_mean": {m: 0.36 for m in PROBE_METRICS},
            "controls_per_world": mock_ctrl_rows,
        }
        for wtag in ("mirror_b4", "mirror_s_long")
        for s in (0, 1)
    ]
    out = aggregate_seed_job_results(
        mock_jobs,
        worlds_run=("mirror_b4", "mirror_s_long"),
        train_seeds=(0, 1),
        era_len=2400,
        preflight_res={"zero_banned_hits": True},
        sched_stats={"total_tasks": 4, "balance_efficiency": 0.95},
        config={"genome_dim": GENOME_DIM},
    )
    assert out["scheduler_stats"]["balance_efficiency"] == 0.95
    assert set(out["worlds"].keys()) == {"mirror_b4", "mirror_s_long"}
    for wtag in ("mirror_b4", "mirror_s_long"):
        wrep = out["worlds"][wtag]
        assert wrep["canonical_eval_1200_ci95"] is not None
        assert len(wrep["causal_controls"]) == 5
        assert wrep["causal_controls"]["no_plasticity"]["paired_diff_vs_intact"]["commit_acc"]["diff_mean"] > 0.0
