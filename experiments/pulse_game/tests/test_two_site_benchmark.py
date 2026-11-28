from dataclasses import fields
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.pulse_game import two_site_benchmark as benchmark


def networks(birth=732):
    stream = benchmark.stream
    model = stream.sites.body.RecallGraph(birth).eval().requires_grad_(False)
    head = stream.Stream(birth, "sense_guided", stream.old.port.MotorPort("plastic", 0, birth))
    return model, head


def data(visits=4, window=48):
    best = np.tile(np.array([[[0, 1]], [[1, 0]]], dtype=np.uint8), (1, visits, 1))
    best[0, 2:, 0] = 1
    best[1, 3:, 1] = 1
    return dict(scenario="mixed", case_id=np.array([10, 11], dtype=np.uint64), family_id=np.array([20, 21], dtype=np.uint64),
                goal=np.array([0, 3]), site_flip=np.array([1, 0]), room_flip=np.array([0, 1]), window=window,
                site=np.tile([[0, 1], [1, 0]], (1, (visits + 1) // 2))[:, :visits].astype(np.uint8),
                best=best, visual_best=1 - best, starts=np.repeat(np.array([[0, window - 2], [9, 3]])[:, None], visits, 1),
                draws=np.random.default_rng(3).random((2, visits, 2), dtype=np.float32))


@pytest.mark.parametrize("visits,window", [(2, 16), (4, 48)])
def test_real_rollout_matches_older_replay_tick_for_tick(visits, window, monkeypatch):
    model, head = networks()
    batch = data(visits, window)
    tick = model.tick
    observed_ticks = 0

    def count_tick(*args, **kwargs):
        nonlocal observed_ticks
        observed_ticks += 1
        return tick(*args, **kwargs)

    monkeypatch.setattr(model, "tick", count_tick)
    with torch.no_grad():
        actual = benchmark.run_lives(model, head, batch, integrate=True)
        # Each current-probability probe runs one extra hypothetical trial on a separate state.
        assert actual.ticks_per_life == visits * (benchmark.PRE_TICKS + 6 + window)
        assert observed_ticks == actual.ticks_per_life + visits * benchmark.ev.WORLD.TRIAL_TICKS
        state = model.start(2)
        trace, memory = head.start(2)
        for t in range(visits):
            table = np.column_stack((batch["goal"], batch["best"][:, t], batch["site_flip"], batch["room_flip"]))
            scene = benchmark.ev.SITES.make_game(table)
            best = torch.as_tensor(batch["visual_best"][:, t], dtype=torch.long)
            site = torch.as_tensor(batch["site"][:, t], dtype=torch.long)
            draws = torch.as_tensor(batch["draws"][:, t])
            starts = batch["starts"][:, t].copy()
            state, trace, memory, rows, codes = benchmark.ev.actual_visit(
                model, head, state, trace, memory, scene, site, draws, best, starts, window, False,
            )
            np.testing.assert_array_equal(actual.query[:, t], rows[:, 3])
            np.testing.assert_array_equal(actual.door[:, t], rows[:, 4])
            np.testing.assert_array_equal(actual.room[:, t], rows[:, 5])
            np.testing.assert_array_equal(actual.endpoint[:, t], rows[:, 6])
            np.testing.assert_array_equal(actual.paid[:, t], rows[:, 7])
            good = batch["best"][np.arange(2), t, site]
            np.testing.assert_array_equal(actual.paid[:, t], np.where(actual.door[:, t].numpy() == good, 1, -1))
            np.testing.assert_array_equal(actual.expected[:, t], np.where(good, rows[:, 0], 1 - rows[:, 0]))
            np.testing.assert_array_equal(codes[6 + starts[:, 1], np.arange(2)] >> 8,
                                          np.where(actual.paid[:, t] > 0, 1, 2))
    for part in fields(state):
        torch.testing.assert_close(getattr(actual.state, part.name), getattr(state, part.name), atol=0, rtol=0)
    torch.testing.assert_close(actual.trace, trace, atol=0, rtol=0)
    torch.testing.assert_close(actual.memory, memory, atol=0, rtol=0)


def test_training_has_no_teacher_and_later_choices_differentiate_through_earlier_receipts(monkeypatch):
    model, head = networks()
    batch = data()
    post_states = []
    original_run = head.run

    def record(trace, memory, inputs, activities):
        result = original_run(trace, memory, inputs, activities)
        assert activities is None
        if inputs.shape[0] == 6 + batch["window"]:
            post_states.append(result[:2])
        return result

    def fail_teacher(*_):
        pytest.fail("Teacher address was used")

    monkeypatch.setattr(head, "run", record)
    monkeypatch.setattr(head.inherited, "key", fail_teacher)
    run = benchmark.run_lives(model, head, batch, exploration=.12)
    assert run.expected is None
    trace_gradient, memory_gradient = torch.autograd.grad(run.logp[:, -1].sum(), post_states[0], retain_graph=True)
    assert trace_gradient.abs().sum() > 0 and memory_gradient.abs().sum() > 0
    returns = torch.stack([run.paid[:, t:].sum(1) for t in range(run.paid.shape[1])], 1)
    expected_loss = -(run.logp * (returns - returns.flip((0,)))).mean()
    loss = benchmark.policy_loss(run)
    torch.testing.assert_close(loss, expected_loss)
    loss.backward()
    assert all(p.grad is None for p in model.parameters())
    assert all(p.grad is None for p in head.inherited.parameters())
    assert head.direction.weight.grad.abs().sum() > 0


@torch.no_grad()
def test_hidden_truth_and_receipt_timing_cannot_change_the_first_actions():
    model, head = networks()
    batch = data(visits=1)
    changed = dict(batch, best=1 - batch["best"], visual_best=1 - batch["visual_best"],
                   starts=batch["starts"].copy()[:, :, ::-1].copy())
    normal = benchmark.run_lives(model, head, batch, integrate=True)
    edited = benchmark.run_lives(model, head, changed, integrate=True)
    for name in ("query", "door", "logp", "room"):
        torch.testing.assert_close(getattr(normal, name), getattr(edited, name), atol=0, rtol=0)
    torch.testing.assert_close(normal.paid, -edited.paid, atol=0, rtol=0)
    torch.testing.assert_close(normal.expected + edited.expected, torch.ones_like(normal.expected), atol=0, rtol=0)


def test_metric_masks_need_the_right_receipts_and_never_count_the_current_one():
    sites = np.array([[0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1], [0, 1, 0, 1, 1, 0, 0, 1, 0, 0, 1]])
    best = np.broadcast_to([0, 1], (*sites.shape, 2)).copy()
    best[:, 4:8, 0] = 1
    shown = best.copy()
    shown[:, 0, 0] = 1
    masks = benchmark.metric_masks(dict(site=sites, best=best, visual_best=shown), dual=True)
    expected = dict(first_encounter=[0, 1], experienced_conflict_return=[2, 3, 10], misleading_conflict_return=[2],
                    reversal_first_encounter=[4, 8], post_reversal_acquisition=[6, 9], old_site_retention=[5, 10],
                    dual_probe=[4, 8], late=[8, 9, 10], last_visit=[10], all=list(range(11)))
    for name, positions in expected.items():
        assert np.flatnonzero(masks[name][0]).tolist() == positions, name
    # The second life took the old-site route before experiencing the flipped site.
    assert np.flatnonzero(masks["old_site_retention"][1]).tolist() == [10]
    assert np.flatnonzero(masks["dual_probe"][1]).tolist() == [8]


@torch.no_grad()
def test_dual_probes_use_one_actual_snapshot_and_leave_the_lived_stream_unchanged():
    model, head = networks()
    batch = data()
    mask = benchmark.metric_masks(batch, dual=True)["dual_probe"]
    assert mask.any()
    live = benchmark.run_lives(model, head, batch, integrate=True)
    probed = benchmark.run_lives(model, head, batch, integrate=True, dual_mask=mask)
    for name in ("trace", "memory", "paid", "query", "door", "room", "endpoint", "logp", "expected"):
        torch.testing.assert_close(getattr(live, name), getattr(probed, name), atol=0, rtol=0)
    for part in fields(live.state):
        torch.testing.assert_close(getattr(live.state, part.name), getattr(probed.state, part.name), atol=0, rtol=0)
    for row, t in zip(*np.where(mask), strict=True):
        continued = {key: value[:, :t + 1] if key in ("site", "best", "visual_best", "starts", "draws") else value
                     for key, value in batch.items()}
        prefix = benchmark.run_lives(model, head, continued)
        table = np.column_stack((batch["goal"], batch["best"][:, t], batch["site_flip"], batch["room_flip"]))
        scene = benchmark.ev.SITES.make_game(table)
        oracle = []
        for other in (False, True):
            identity = torch.as_tensor(batch["site"][:, t] ^ int(other), dtype=torch.long)
            _, _, _, rows, _ = benchmark.ev.actual_visit(
                model, head, prefix.state, prefix.trace, prefix.memory, scene, identity,
                torch.as_tensor(batch["draws"][:, t]), torch.as_tensor(batch["visual_best"][:, t], dtype=torch.long),
                batch["starts"][:, t], batch["window"], False,
            )
            good = batch["best"][row, t, identity[row]]
            oracle.append(rows[row, 0] if good else 1 - rows[row, 0])
        new, old = oracle
        expected = torch.as_tensor([new, old, new * old])
        torch.testing.assert_close(probed.dual[row, t], expected, atol=1e-6, rtol=0)


def test_dual_probe_strata_split_on_the_current_true_doors():
    model, head = networks()
    head.eval().requires_grad_(False)
    batch = data()
    # The first life reverses from opposite to equal doors; the other reverses the other way.
    batch["best"][1, :2] = [1, 1]
    batch["best"][1, 2:] = [1, 0]
    batch["visual_best"][:] = [0, 0]
    dataset = SimpleNamespace(manifest_sha256="manifest-hash", batches=lambda *_, **__: iter((batch,)))
    report = benchmark.evaluate(dataset, "extension", model, head, batch_size=2, dual_probe=True)["dual_probe"]
    mask = benchmark.metric_masks(batch, dual=True)["dual_probe"]
    with torch.no_grad():
        scores = benchmark.run_lives(model, head, batch, dual_mask=mask).dual[:, 2, :].numpy()
    assert report["overall"]["snapshots"] == 2
    aggregate = []
    for name, row in (("opposite_best_doors", 1), ("same_best_door", 0)):
        cell = report["true_map_agreement"][name]
        assert cell["snapshots"] == cell["lives"] == cell["families"] == 1
        values = [cell[key] for key in ("new_site_expected", "old_site_expected", "both_sites_expected")]
        np.testing.assert_allclose(values, scores[row], rtol=0, atol=0)
        aggregate.append(values)
    overall = [report["overall"][key] for key in ("new_site_expected", "old_site_expected", "both_sites_expected")]
    np.testing.assert_allclose(overall, np.mean(aggregate, axis=0), rtol=0, atol=0)


def test_training_uses_train_only_and_checkpoint_round_trips_without_prior_fit_loader(tmp_path, monkeypatch):
    model, head = networks()
    original_weight = head.trace.weight_ih_l0.detach().clone()
    batch = data()
    calls = []

    def batches(split, batch_size, **kwargs):
        calls.append((split, batch_size, kwargs))
        yield batch

    monkeypatch.setattr(benchmark.fit, "load_final", lambda *_: (model, head, "inherited-sha"))
    dataset = SimpleNamespace(manifest_sha256="manifest-hash", batches=batches)
    output = tmp_path / "born732.pt"
    stats = benchmark.train(dataset, output, birth=732, batch_size=2, epochs=1, seed=11, lr=.012, exploration=.12)
    assert stats["training"]["visits"] == 8
    assert calls == [("train", 2, {"shuffle_seed": 11})]
    assert not torch.equal(original_weight, head.trace.weight_ih_l0)
    digest = benchmark.fit.digest(output)

    def fail_reload(*_):
        pytest.fail("Saved benchmark checkpoint invoked the prior fit loader")

    monkeypatch.setattr(benchmark.fit, "load_final", fail_reload)
    frozen_model, frozen_head, birth = benchmark.load_checkpoint(output, dataset)
    prediction = benchmark.evaluate(dataset, "extension", frozen_model, frozen_head, batch_size=2, dual_probe=True)
    assert birth == 732 and benchmark.fit.digest(output) == digest
    assert prediction["body_ticks"] == 2 * 4 * (benchmark.PRE_TICKS + 6 + batch["window"])
    assert prediction["overall"]["all"]["visits"] == 8
    assert prediction["overall"]["all"]["lives"] == 2
    assert prediction["lengths"]["4"]["all"] == prediction["scenarios"]["mixed"]["all"]
    assert prediction["dual_probe"]["true_map_agreement"]["opposite_best_doors"] == {
        "snapshots": 0, "lives": 0, "families": 0,
        "new_site_expected": None, "old_site_expected": None, "both_sites_expected": None,
    }
    with pytest.raises(ValueError, match="manifest hash"):
        benchmark.load_checkpoint(output, SimpleNamespace(manifest_sha256="wrong"))
    with pytest.raises(ValueError, match="held-out"):
        benchmark.evaluate(dataset, "train", frozen_model, frozen_head, batch_size=2)
    with pytest.raises(FileExistsError):
        benchmark.new_output(output, lambda out: out.write(b"unrelated"))
    assert benchmark.fit.digest(output) == digest
