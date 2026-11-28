import numpy as np
import pytest
import torch

from experiments.pulse_game.two_site_data import DEFAULT_ROOT, Dataset
from experiments.pulse_game.two_site_env import TwoSiteEnv
from experiments.pulse_game.unified_plastic_graph import (
    UnifiedPlasticGraph,
    _checkpoint_payload,
    _CUDAGraphStep,
    _delta_chunk_loop,
    _delta_chunk_triangular,
    across_batch_door_contrast_loss,
    across_batch_mod_contrast_loss,
    build_feedback,
    build_prompt,
    evaluate,
    load_checkpoint,
    new_output,
    per_neuron_door_contrast_loss,
    pick,
    policy_loss,
    run_lives,
    self_observable_gate_loss,
    self_observable_key_loss,
    self_observable_key_loss_v2,
    self_observable_key_loss_v3,
    state_digest,
)


def _synthetic_batch(window=16, visits=4):
    return {
        "case_id": np.array([101, 202], dtype=np.uint64),
        "family_id": np.array([11, 22], dtype=np.uint64),
        "goal": np.array([2, 5], dtype=np.uint8),
        "site_flip": np.array([0, 1], dtype=np.uint8),
        "room_flip": np.array([1, 0], dtype=np.uint8),
        "site": np.array([[0, 1, 0, 1], [1, 1, 0, 0]], dtype=np.uint8)[:, :visits],
        "best": np.array(
            [
                [[0, 1], [1, 0], [1, 1], [0, 0]],
                [[1, 0], [0, 1], [0, 1], [1, 0]],
            ],
            dtype=np.uint8,
        )[:, :visits],
        "visual_best": np.array(
            [
                [[1, 0], [1, 0], [0, 1], [1, 0]],
                [[0, 1], [1, 1], [1, 0], [0, 1]],
            ],
            dtype=np.uint8,
        )[:, :visits],
        "starts": np.array(
            [
                [[0, 12], [6, 6], [12, 0], [0, 0]],
                [[12, 6], [0, 12], [6, 0], [12, 12]],
            ],
            dtype=np.uint16,
        )[:, :visits],
        "draws": np.array(
            [
                [[0.1, 0.25], [0.4, 0.75], [0.9, 0.49], [0.3, 0.61]],
                [[0.8, 0.51], [0.2, 0.15], [0.6, 0.85], [0.5, 0.33]],
            ],
            dtype=np.float32,
        )[:, :visits],
        "scenario": "synthetic",
        "window": window,
    }


def test_bit_exact_environment_parity_validation_and_extension():
    ds = Dataset(DEFAULT_ROOT)
    for split in ("validation", "extension"):
        batch = next(ds.batches(split, batch_size=6, shuffle_seed=123))
        goal_table = torch.tensor(
            [list(p) for p in __import__("itertools").permutations((-1, 0, 1))],
            dtype=torch.float32,
        )
        site = torch.as_tensor(batch["site"], dtype=torch.long)
        best = torch.as_tensor(batch["best"], dtype=torch.long)
        shown = torch.as_tensor(batch["visual_best"], dtype=torch.long)
        starts = torch.as_tensor(batch["starts"], dtype=torch.long)
        site_flip = torch.as_tensor(batch["site_flip"], dtype=torch.long)
        room_flip = torch.as_tensor(batch["room_flip"], dtype=torch.long)
        goal_vec = goal_table[torch.as_tensor(batch["goal"], dtype=torch.long)]
        window = int(batch["window"])

        for door in (0, 1):
            envs = [TwoSiteEnv(batch, row) for row in range(len(batch["case_id"]))]
            prompts = [env.reset() for env in envs]
            door_t = torch.full((len(envs),), door, dtype=torch.long)
            for t in range(site.shape[1]):
                vec_prompt = build_prompt(site[:, t], site_flip, goal_vec).numpy()
                vec_fb, vec_paid = build_feedback(
                    site[:, t], best[:, t], shown[:, t], room_flip, goal_vec, door_t, starts[:, t], window
                )
                vec_fb_np = vec_fb.numpy()
                vec_paid_np = vec_paid.numpy()
                for row, env in enumerate(envs):
                    np.testing.assert_array_equal(vec_prompt[:, row, :], prompts[row])
                    tr = env.step(door)
                    np.testing.assert_array_equal(vec_fb_np[:, row, :], tr.feedback)
                    assert vec_paid_np[row] == float(tr.reward)
                    prompts[row] = tr.next_prompt
            assert all(p is None for p in prompts)

    batch = _synthetic_batch()
    env = TwoSiteEnv(batch, 0)
    env.reset()
    logit = torch.tensor([0.85])
    draw = torch.tensor([batch["draws"][0, 0, 1]])
    door, p_exec, _ = pick(logit, draw, exploration=0.12)
    tr = env.step_probability(float(p_exec.item()))
    expected_reward = 1 if int(door.item()) == int(batch["best"][0, 0, batch["site"][0, 0]]) else -1
    assert tr.reward == expected_reward


def test_zero_activity_finite_gradients_and_contraction_safety():
    model = UnifiedPlasticGraph(width=12, key_mode="relu", plastic=True, value_scale=2.0, seed=7)
    h, Fw = model.start(4)
    xs = torch.zeros(10, 4, 10)
    h_out, Fw_out = model.advance(h, Fw, xs)
    loss = model.logit(h_out, Fw_out).sum() + Fw_out.sum()
    loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing grad for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite grad for {name}"

    model_eval = UnifiedPlasticGraph(width=8, key_mode="relu", plastic=True, value_scale=2.0, seed=9)
    with torch.no_grad():
        # Freeze soma at h_tiny while writing +value_scale repeatedly along k(h_tiny)
        model_eval.soma.weight_ih_l0.zero_()
        model_eval.soma.weight_hh_l0.zero_()
        model_eval.soma.bias_ih_l0.zero_()
        model_eval.soma.bias_hh_l0.zero_()
        model_eval.soma.bias_ih_l0[8:16].fill_(100.0)  # z ~ 1 => h stays exactly at h_tiny
        model_eval.key_proj.weight.copy_(torch.eye(8))
        model_eval.gate_proj.weight.zero_()
        model_eval.gate_proj.bias.fill_(10.0)  # g ~ 1
        model_eval.post_proj.weight.zero_()
        model_eval.post_proj.bias.fill_(10.0)
        model_eval.mod_proj.weight.zero_()
        model_eval.mod_proj.bias.fill_(10.0)   # v ~ +value_scale

        h_tiny = torch.zeros(1, 2, 8)
        h_tiny[0, :, 0] = 1e-4
        Fw_tiny = torch.zeros(2, 8, 8)
        xs_tiny = torch.zeros(200, 2, 10)
        _, Fw_after = model_eval.advance(h_tiny, Fw_tiny, xs_tiny)
        k, _ = model_eval.compute_key(h_tiny[0])
        readout = torch.bmm(Fw_after, k.unsqueeze(-1)).squeeze(-1)
        assert torch.isfinite(Fw_after).all()
        assert readout.abs().max().item() <= model_eval.value_scale + 1e-5


def test_relu_vs_tanh_antiparallel_orthogonality():
    for mode, expected_interference in (("relu", 0.0), ("tanh", 2.0)):
        m = UnifiedPlasticGraph(width=6, key_mode=mode, plastic=True, value_scale=2.0, eps=1e-6, seed=3)
        with torch.no_grad():
            m.soma.weight_ih_l0.zero_()
            m.soma.weight_hh_l0.zero_()
            m.soma.bias_ih_l0.zero_()
            m.soma.bias_hh_l0.zero_()
            m.soma.bias_ih_l0[6:12].fill_(100.0)  # hold h constant across 1-tick write
            m.key_proj.weight.copy_(torch.eye(6))
            m.gate_proj.weight.zero_()
            m.gate_proj.bias.fill_(12.0)  # g ~ 1.0
            m.post_proj.weight.zero_()
            m.post_proj.bias.fill_(12.0)
            m.mod_proj.weight.zero_()
            m.mod_proj.bias.fill_(12.0)   # v ~ +2.0

            ha = torch.tensor([[[1.0, 0.5, 0.0, 0.0, 0.0, 0.0]]])
            hb = -ha.clone()
            if mode == "relu":
                hb[0, 0, 3] = 1.0
                hb[0, 0, 4] = 0.5

            Fw = torch.zeros(1, 6, 6)
            ka, _ = m.compute_key(ha[0])
            kb, _ = m.compute_key(hb[0])
            cos_ab = torch.dot(ka[0], kb[0]).item() / (ka[0].norm().item() * kb[0].norm().item())
            if mode == "relu":
                assert abs(cos_ab) < 1e-6
            else:
                assert abs(abs(cos_ab) - 1.0) < 1e-5

            before_on_a = torch.bmm(Fw, ka.unsqueeze(-1)).squeeze(-1)
            _, Fw_after = m.advance(hb, Fw, torch.zeros(1, 1, 10))
            after_on_a = torch.bmm(Fw_after, ka.unsqueeze(-1)).squeeze(-1)
            change_on_a = (after_on_a - before_on_a).abs().mean().item()
            if mode == "relu":
                assert change_on_a < 1e-6
            else:
                assert abs(change_on_a - expected_interference) < 1e-2


def test_self_observable_losses_no_hidden_leakage_and_finite_grads():
    model = UnifiedPlasticGraph(width=10, key_mode="relu", plastic=True, seed=5)
    b1 = _synthetic_batch(window=16, visits=4)
    b2 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in b1.items()}
    # Flip hidden site_flip AND flip true site together so visible marker (site ^ site_flip) is unchanged!
    b2["site_flip"] = 1 - b1["site_flip"]
    b2["site"] = 1 - b1["site"]
    b2["best"] = b1["best"][:, :, ::-1].copy()
    b2["visual_best"] = b1["visual_best"][:, :, ::-1].copy()

    r1 = run_lives(model, b1, device=torch.device("cpu"), collect_aux=True)
    r2 = run_lives(model, b2, device=torch.device("cpu"), collect_aux=True)
    torch.testing.assert_close(r1["k_choices"], r2["k_choices"], atol=0.0, rtol=0.0)
    torch.testing.assert_close(r1["k_tastes"], r2["k_tastes"], atol=0.0, rtol=0.0)
    torch.testing.assert_close(r1["visible_markers"], r2["visible_markers"])

    k_loss = self_observable_key_loss(r1["k_choices"], r1["k_tastes"], r1["visible_markers"])
    d_loss = per_neuron_door_contrast_loss(r1["post_tastes"], r1["own_doors"])
    g_loss = self_observable_gate_loss(r1["prompt_g_logits"], r1["fb_g_logits"], r1["fb_taste_masks"])

    # Polarity-invariance of per_neuron_door_contrast_loss
    d_loss_neg = per_neuron_door_contrast_loss(-r1["post_tastes"], r1["own_doors"])
    assert abs(d_loss.item() - d_loss_neg.item()) < 1e-6

    # Gate loss on detached-h logits must leave zero grad on soma and nonzero finite grad on gate_proj
    model.zero_grad(set_to_none=True)
    g_loss.backward(retain_graph=True)
    for name, param in model.named_parameters():
        if name.startswith("soma."):
            assert param.grad is None, f"Detached gate loss leaked into {name}"
        elif name.startswith("gate_proj."):
            assert param.grad is not None and torch.isfinite(param.grad).all() and param.grad.abs().sum().item() > 0

    model.zero_grad(set_to_none=True)
    p_loss = policy_loss(r1["paid"], r1["logp"])
    (p_loss + k_loss + d_loss + g_loss).backward()
    for name, param in model.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), f"Bad grad for {name}"


def test_soft_logit_cap():
    model = UnifiedPlasticGraph(width=8, key_mode="relu", plastic=True, seed=21)
    with torch.no_grad():
        model.raw_gain.fill_(50.0)
        h, Fw = model.start(4)
        h[0, :, 1] = 1.0
        h[0, :, 0] = -1.0
        logit = model.logit(h, Fw)
        assert torch.all(logit.abs() <= 6.0 + 1e-6)


def test_no_future_visit_leakage():
    model = UnifiedPlasticGraph(width=10, key_mode="relu", plastic=True, seed=11).eval()
    b1 = _synthetic_batch(window=16, visits=4)
    b2 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in b1.items()}
    b2["site"][:, 2:] ^= 1
    b2["best"][:, 2:] ^= 1
    b2["visual_best"][:, 2:] ^= 1
    b2["starts"][:, 2:] = 12
    b2["draws"][:, 2:] = 0.99

    r1 = run_lives(model, b1, device=torch.device("cpu"), exploration=0.0)
    r2 = run_lives(model, b2, device=torch.device("cpu"), exploration=0.0)
    torch.testing.assert_close(r1["expected"][:, :2], r2["expected"][:, :2], atol=0.0, rtol=0.0)
    torch.testing.assert_close(r1["door"][:, :2], r2["door"][:, :2], atol=0, rtol=0)
    torch.testing.assert_close(r1["paid"][:, :2], r2["paid"][:, :2], atol=0.0, rtol=0.0)


def test_plastic_off_ablation_and_trace_parity():
    batch = _synthetic_batch(window=16, visits=3)
    m_off = UnifiedPlasticGraph(width=10, key_mode="relu", plastic=False, seed=13).eval()
    run = run_lives(m_off, batch, device=torch.device("cpu"))
    assert torch.count_nonzero(run["Fw"]).item() == 0

    m_on = UnifiedPlasticGraph(width=10, key_mode="relu", plastic=True, seed=13).eval()
    h0, F0 = m_on.start(2)
    xs = torch.randn(7, 2, 10)
    h1, F1 = m_on.advance(h0, F0, xs)
    h2, F2, h_seq, k_seq, g_seq = m_on.advance_with_trace(h0, F0, xs)
    torch.testing.assert_close(h1, h2, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(F1, F2, atol=1e-6, rtol=1e-6)
    assert h_seq.shape == (7, 2, 10) and k_seq.shape == (7, 2, 10) and g_seq.shape == (7, 2, 10)


def test_checkpoint_roundtrip_and_frozen_eval_immutability(tmp_path):
    ds = Dataset(DEFAULT_ROOT)
    model = UnifiedPlasticGraph(width=12, key_mode="relu", plastic=True, seed=17).eval().requires_grad_(False)
    ckpt_path = tmp_path / "model.pt"
    payload = _checkpoint_payload(model, ds, training={"updates": 1})
    new_output(ckpt_path, lambda out: torch.save(payload, out))

    loaded, _ = load_checkpoint(ckpt_path, ds, device=torch.device("cpu"))
    before = state_digest(loaded.state_dict())
    r1 = evaluate(ds, "validation", model, batch_size=512, scenarios=["stable_truthful"], dual_probe=True)
    r2 = evaluate(ds, "validation", loaded, batch_size=512, scenarios=["stable_truthful"], dual_probe=True)
    after = state_digest(loaded.state_dict())
    assert before == after
    assert r1["overall"]["all"]["sum_expected"] == pytest.approx(r2["overall"]["all"]["sum_expected"], abs=1e-9)
    assert r1["dual_probe"]["overall"]["both_sites_expected"] == pytest.approx(
        r2["dual_probe"]["overall"]["both_sites_expected"], abs=1e-9
    )


def test_delta_chunk_triangular_matches_loop_forward_and_backward():
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))

    for dev in devices:
        torch.manual_seed(101)
        for steps in (15, 22, 54):
            batch, width = 4, 24
            raw_k = torch.randn(steps, batch, width, device=dev)
            k0 = raw_k / raw_k.norm(dim=-1, keepdim=True)
            # Include boundary cases: repeated identical keys, alternating keys, g=0, g=1, k=0.
            k_identical = torch.zeros_like(k0)
            k_identical[:, :, 0] = 1.0
            k_alt = k0.clone()
            k_alt[1::2] = -k_alt[::2][: k_alt[1::2].shape[0]]
            k_zero = torch.zeros_like(k0)

            cases = [
                ("random", k0, torch.rand(steps, batch, 1, device=dev), torch.sigmoid(torch.randn(steps, batch, width, device=dev))),
                ("g_zero", k0, torch.rand(steps, batch, 1, device=dev), torch.zeros(steps, batch, width, device=dev)),
                ("g_one_identical", k_identical, torch.ones(steps, batch, 1, device=dev), torch.ones(steps, batch, width, device=dev)),
                ("g_one_alternating", k_alt, torch.ones(steps, batch, 1, device=dev), torch.ones(steps, batch, width, device=dev)),
                ("k_zero", k_zero, torch.zeros(steps, batch, 1, device=dev), torch.sigmoid(torch.randn(steps, batch, width, device=dev))),
            ]

            for label, k_base, c_base, g_base in cases:
                Fw_base = 0.25 * torch.randn(batch, width, width, device=dev)
                v_base = 2.0 * torch.randn(steps, batch, width, device=dev)
                proj = torch.randn(batch, width, width, device=dev)

                tensors_loop = [t.detach().clone().requires_grad_(True) for t in (Fw_base, k_base, c_base, g_base, v_base)]
                tensors_tri = [t.detach().clone().requires_grad_(True) for t in (Fw_base, k_base, c_base, g_base, v_base)]

                out_loop = _delta_chunk_loop(*tensors_loop)
                out_tri = _delta_chunk_triangular(*tensors_tri)

                fwd_diff = (out_loop - out_tri).abs().max().item()
                assert fwd_diff < 1e-5, f"{dev} T={steps} {label} fwd_diff={fwd_diff}"

                (out_loop * proj).sum().backward()
                (out_tri * proj).sum().backward()
                for name, tl, tt in zip(("Fw", "k", "c", "g", "v"), tensors_loop, tensors_tri, strict=True):
                    assert tl.grad is not None and tt.grad is not None
                    gdiff = (tl.grad - tt.grad).abs().max().item()
                    assert gdiff < 1e-4, f"{dev} T={steps} {label} grad({name}) diff={gdiff}"

        # Also verify end-to-end model advance(), run_lives(), and inference_mode -> train transition.
        batch_data = _synthetic_batch(window=48, visits=4)
        m_loop = UnifiedPlasticGraph(width=24, key_mode="relu", plastic=True, seed=31, delta_mode="loop").to(dev)
        m_tri = UnifiedPlasticGraph(width=24, key_mode="relu", plastic=True, seed=31, delta_mode="triangular").to(dev)
        with torch.inference_mode():
            r_loop = run_lives(m_loop.eval(), batch_data, device=dev, collect_aux=True)
            r_tri = run_lives(m_tri.eval(), batch_data, device=dev, collect_aux=True)
            assert (r_loop["Fw"] - r_tri["Fw"]).abs().max().item() < 1e-5
            assert (r_loop["expected"] - r_tri["expected"]).abs().max().item() < 1e-5
            assert (r_loop["drift_loss"] - r_tri["drift_loss"]).abs().item() < 1e-5

        # Cached eye created during inference_mode must not break subsequent gradient training.
        m_tri.train()
        r_train = run_lives(m_tri, batch_data, device=dev, collect_aux=True)
        loss = (
            policy_loss(r_train["paid"], r_train["logp"])
            + r_train["drift_loss"]
            + across_batch_door_contrast_loss(r_train["post_tastes"], r_train["own_doors"])
            + across_batch_mod_contrast_loss(r_train["mod_tastes"], r_train["taste_signs"])
        )
        loss.backward()
        for name, param in m_tri.named_parameters():
            assert param.grad is not None and torch.isfinite(param.grad).all(), f"Bad grad on {name} ({dev})"


def test_v2_self_observable_losses_block_room_flip_cheat_and_zero_hidden_leakage():
    torch.manual_seed(77)
    batch, visits, width = 32, 6, 8
    own_door = torch.randint(0, 2, (batch, visits))
    room_flip = torch.randint(0, 2, (batch, 1))
    room = own_door ^ room_flip

    s_door = (2.0 * own_door.float() - 1.0).unsqueeze(-1).expand(batch, visits, width)
    s_room = (2.0 * room.float() - 1.0).unsqueeze(-1).expand(batch, visits, width)

    loss_pos = across_batch_door_contrast_loss(s_door, own_door).item()
    loss_neg = across_batch_door_contrast_loss(-s_door, own_door).item()
    loss_room_cheat = across_batch_door_contrast_loss(s_room, own_door).item()
    assert loss_pos < 1e-6
    assert loss_neg < 1e-6
    assert loss_room_cheat > 1.8

    taste_sign = 2 * torch.randint(0, 2, (batch, visits)) - 1
    m_pos = taste_sign.float().unsqueeze(-1).expand(batch, visits, width)
    assert across_batch_mod_contrast_loss(m_pos, taste_sign).item() < 1e-6
    assert across_batch_mod_contrast_loss(-m_pos, taste_sign).item() < 1e-6
    assert across_batch_mod_contrast_loss(torch.zeros_like(m_pos), taste_sign).item() == pytest.approx(1.0, abs=1e-6)

    # Zero hidden-label leakage across all v2 auxiliary terms
    model = UnifiedPlasticGraph(width=12, key_mode="relu", plastic=True, gate_bias_min=0.0, gate_bias_max=5.0, seed=19)
    b1 = _synthetic_batch(window=16, visits=4)
    b2 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in b1.items()}
    b2["site_flip"] = 1 - b1["site_flip"]
    b2["site"] = 1 - b1["site"]
    b2["best"] = b1["best"][:, :, ::-1].copy()
    b2["visual_best"] = b1["visual_best"][:, :, ::-1].copy()

    r1 = run_lives(model, b1, device=torch.device("cpu"), collect_aux=True)
    r2 = run_lives(model, b2, device=torch.device("cpu"), collect_aux=True)

    for fn in (
        lambda r: self_observable_key_loss_v2(r["k_choices"], r["k_tastes"], r["k_fb_ends"], r["visible_markers"]),
        lambda r: across_batch_door_contrast_loss(r["post_tastes"], r["own_doors"]),
        lambda r: across_batch_mod_contrast_loss(r["mod_tastes"], r["taste_signs"]),
        lambda r: self_observable_gate_loss(r["prompt_g_logits"], r["fb_g_logits"], r["fb_taste_masks"], non_taste_margin=2.5),
        lambda r: r["drift_loss"],
    ):
        assert abs(fn(r1).item() - fn(r2).item()) < 1e-6

    # Detached aux losses for gate_proj & mod_proj must leave zero grad on soma
    model.zero_grad(set_to_none=True)
    aux_detached = (
        across_batch_mod_contrast_loss(r1["mod_tastes"], r1["taste_signs"])
        + self_observable_gate_loss(r1["prompt_g_logits"], r1["fb_g_logits"], r1["fb_taste_masks"], non_taste_margin=2.5)
    )
    aux_detached.backward(retain_graph=True)
    for name, param in model.named_parameters():
        if name.startswith("soma."):
            assert param.grad is None, f"Detached gate/mod loss leaked into {name}"
        elif name.startswith(("gate_proj.", "mod_proj.")):
            assert param.grad is not None and torch.isfinite(param.grad).all()

    model.zero_grad(set_to_none=True)
    total = (
        policy_loss(r1["paid"], r1["logp"])
        + 0.5 * self_observable_key_loss_v2(r1["k_choices"], r1["k_tastes"], r1["k_fb_ends"], r1["visible_markers"])
        + 0.5 * across_batch_door_contrast_loss(r1["post_tastes"], r1["own_doors"])
        + 0.5 * across_batch_mod_contrast_loss(r1["mod_tastes"], r1["taste_signs"])
        + 1.0 * self_observable_gate_loss(r1["prompt_g_logits"], r1["fb_g_logits"], r1["fb_taste_masks"], non_taste_margin=2.5)
        + 0.5 * r1["drift_loss"]
    )
    total.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), f"Bad grad for {name}"


def test_cuda_graph_training_matches_eager_and_survives_eval_checkpoint():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for CUDAGraph parity test")
    dev = torch.device("cuda")
    ds = Dataset(DEFAULT_ROOT)
    b_full = next(ds.batches("train", 16, shuffle_seed=901))
    batches = []
    for k in range(3):
        sub = {
            key: (val[k * 5 : (k + 1) * 5] if isinstance(val, np.ndarray) else val)
            for key, val in b_full.items()
        }
        batches.append(sub)

    m_eager = UnifiedPlasticGraph(width=24, key_mode="relu", plastic=True, gate_bias_min=0.0, gate_bias_max=5.0, seed=4102, delta_mode="triangular").to(dev)
    m_graph = UnifiedPlasticGraph(width=24, key_mode="relu", plastic=True, gate_bias_min=0.0, gate_bias_max=5.0, seed=4102, delta_mode="triangular").to(dev)
    opt_eager = torch.optim.Adam(m_eager.parameters(), lr=0.012, capturable=True)
    opt_graph = torch.optim.Adam(m_graph.parameters(), lr=0.012, capturable=True)

    from experiments.pulse_game.unified_plastic_graph import _compute_step_losses

    runner = _CUDAGraphStep(
        m_graph,
        opt_graph,
        batches[0],
        device=dev,
        exploration=0.12,
        objective="rl_self_wm_v2",
        collect_aux=True,
        key_weight=0.5,
        door_weight=0.5,
        mod_weight=0.5,
        gate_weight=1.0,
        drift_weight=0.5,
        gate_margin=2.5,
    )

    for step_idx, b in enumerate(batches):
        if step_idx == 2:
            # Verify model.eval() + inference_mode evaluation mid-training does not break CUDAGraph replay.
            m_eager.eval().requires_grad_(False)
            m_graph.eval().requires_grad_(False)
            r_eval = evaluate(ds, "validation", m_graph, batch_size=256, scenarios=["reversal_truthful"], dual_probe=True, device=dev)
            assert np.isfinite(r_eval["dual_probe"]["overall"]["both_sites_expected"])
            m_eager.train().requires_grad_(True)
            m_graph.train().requires_grad_(True)

        run_e = run_lives(m_eager, b, device=dev, exploration=0.12, collect_aux=True)
        loss_e, rl_e, k_e, d_e, mod_e, g_e, dr_e = _compute_step_losses(
            run_e,
            objective="rl_self_wm_v2",
            collect_aux=True,
            key_weight=0.5,
            door_weight=0.5,
            mod_weight=0.5,
            gate_weight=1.0,
            drift_weight=0.5,
            gate_margin=2.5,
        )
        opt_eager.zero_grad(set_to_none=False)
        loss_e.backward()
        norm_e = torch.nn.utils.clip_grad_norm_(m_eager.parameters(), 2.0, error_if_nonfinite=True)
        opt_eager.step()

        stats_g = runner.run(b)
        assert torch.isfinite(stats_g).all()
        assert abs(stats_g[0].item() - rl_e.item()) < 1e-4
        assert abs(stats_g[6].item() - norm_e.item()) < 1e-3

    max_param_diff = max(
        (pe - pg).abs().max().item()
        for pe, pg in zip(m_eager.parameters(), m_graph.parameters(), strict=True)
    )
    assert max_param_diff < 1e-4, f"CUDAGraph diverged from eager: max_param_diff={max_param_diff}"
    max_init_diff = max(
        (pe - p0).abs().max().item()
        for pe, p0 in zip(
            m_eager.parameters(),
            UnifiedPlasticGraph(width=24, key_mode="relu", plastic=True, gate_bias_min=0.0, gate_bias_max=5.0, seed=4102).to(dev).parameters(),
            strict=True,
        )
    )
    assert max_init_diff > 1e-3


def test_v3_key_loss_log_barrier_escapes_near_zero_angle_and_zero_leakage():
    visible_markers = torch.tensor([[0, 1]], dtype=torch.int64)

    # 1. Exact minimum at orthogonal distinct keys (90 deg) and aligned same keys (0 deg)
    k_orth = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]], dtype=torch.float32)
    loss_orth = self_observable_key_loss_v3(k_orth, k_orth, k_orth, visible_markers)
    assert abs(loss_orth.item()) < 1e-6

    # 2. Near-0 deg collapse (theta = 1 deg): log-barrier produces >5x stronger angular gradient than v2
    theta0 = torch.tensor([np.deg2rad(1.0)], dtype=torch.float32, requires_grad=True)
    k0 = torch.tensor([[[1.0, 0.0]]])
    k1_v2 = torch.stack([torch.cos(theta0), torch.sin(theta0)], dim=-1).unsqueeze(1)
    k_v2 = torch.cat([k0, k1_v2], dim=1)
    loss_v2 = self_observable_key_loss_v2(k_v2, k_v2, k_v2, visible_markers)
    (grad_v2,) = torch.autograd.grad(loss_v2, theta0)

    theta1 = torch.tensor([np.deg2rad(1.0)], dtype=torch.float32, requires_grad=True)
    k1_v3 = torch.stack([torch.cos(theta1), torch.sin(theta1)], dim=-1).unsqueeze(1)
    k_v3 = torch.cat([k0, k1_v3], dim=1)
    loss_v3 = self_observable_key_loss_v3(k_v3, k_v3, k_v3, visible_markers)
    (grad_v3,) = torch.autograd.grad(loss_v3, theta1)

    assert loss_v3.item() > loss_v2.item()
    assert grad_v3.item() < 0.0 and grad_v2.item() < 0.0
    assert abs(grad_v3.item()) > 5.0 * abs(grad_v2.item())

    # 3. Exact 0 deg overlap stays finite (clamped denominator) without NaNs
    k_same = torch.tensor([[[1.0, 0.0], [1.0, 0.0]]], dtype=torch.float32, requires_grad=True)
    loss_zero = self_observable_key_loss_v3(k_same, k_same, k_same, visible_markers)
    assert torch.isfinite(loss_zero)
    loss_zero.backward()
    assert torch.isfinite(k_same.grad).all()
