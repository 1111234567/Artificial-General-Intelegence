import numpy as np
import pytest
import torch

from experiments.pulse_game import two_site_benchmark as bench
from experiments.pulse_game import two_site_receipt_fork as fork


def example():
    model = bench.stream.sites.body.RecallGraph(732).eval().requires_grad_(False)
    inherited = bench.stream.old.port.MotorPort("plastic", 0, 732)
    head = bench.stream.Stream(732, "sense_guided", inherited).eval().requires_grad_(False)
    site = np.array([[0, 1, 0, 1, 0, 0, 1, 0], [0, 1, 0, 1, 0, 1, 0, 1],
                     [0, 1, 0, 1, 0, 1, 0, 1]], dtype=np.uint8)
    best = np.broadcast_to(np.array([[0, 0], [0, 1], [1, 0]], dtype=np.uint8)[:, None], (*site.shape, 2)).copy()
    best[:2, 4:, 0] = 1
    shown = best.copy()
    shown[0, 4:, 0] = 0
    starts = np.broadcast_to(np.array([[9, 9], [0, 22], [14, 46]], dtype=np.uint16)[:, None], (*site.shape, 2)).copy()
    ids = np.array([1 << 63, (1 << 63) + 1, (1 << 63) + 2], dtype=np.uint64)
    batch = dict(scenario="mixed", site=site, best=best, visual_best=shown, starts=starts, case_id=ids, family_id=ids - 3,
                 room_flip=np.array([1, 0, 1]), site_flip=np.array([1, 0, 0]), goal=np.array([0, 1, 5]), window=48,
                 draws=np.random.default_rng(29).random((*site.shape, 2), dtype=np.float32))
    return model, head, batch


@torch.inference_mode()
def test_cut_targets_only_the_two_real_gate_entries_and_keeps_original_composition(monkeypatch):
    model, head, batch = example()
    mask = bench.metric_masks(batch, dual=True)["dual_probe"]
    assert np.nonzero(mask)[0].tolist() == [0, 1]
    compose = bench.stream.compose_writes
    calls = []

    def observe(memory, keys, gates, values):
        calls.append((memory.clone(), keys.clone(), gates.clone(), values.clone()))
        return compose(memory, keys, gates, values)

    monkeypatch.setattr(bench.stream, "compose_writes", observe)
    paired = fork.fork_batch(model, head, batch, mask=mask)
    branch_calls = 2 * mask.shape[1] + 2
    assert len(calls) == 2 * branch_calls
    anchor_call = 2 * 4 + 1
    natural, omitted = calls[anchor_call], calls[branch_calls + anchor_call]
    cut = torch.zeros_like(natural[2], dtype=torch.bool)
    cut[15:17, 0] = True
    cut[28:30, 1] = True
    for natural_value, omitted_value in zip(natural, omitted, strict=True):
        if natural_value is not natural[2]:
            assert torch.equal(natural_value, omitted_value)
    assert torch.equal(omitted[2], natural[2].masked_fill(cut, 0.))
    assert (natural[2][cut] > 0).all()
    assert torch.equal(torch.from_numpy(paired.arrays["memory_omit"]), compose(*omitted)[:2])
    assert paired.checks["masked_write_ticks"] == 4
    assert paired.checks["matched_prefix_visits"] == 10
    np.testing.assert_array_equal(paired.arrays["opposite"], [True, False])
    np.testing.assert_array_equal(paired.arrays["misleading"], [True, False])

    original = bench.run_lives(model, head, batch, integrate=True, dual_mask=mask)
    for field in ("query", "door", "paid", "endpoint", "room", "expected", "memory", "trace", "dual"):
        assert torch.equal(getattr(paired.normal, field), getattr(original, field))
    np.testing.assert_array_equal(paired.arrays["case_id"], batch["case_id"][:2])
    assert paired.arrays["case_id"].dtype == np.dtype("<u8")
    for branch in ("normal", "omit"):
        visits = np.column_stack((paired.arrays["old_visit"], paired.arrays["new_visit"]))
        rows = np.arange(2)[:, None]
        run = getattr(paired, branch)
        actual = run.paid.numpy()[rows, visits] > 0
        np.testing.assert_array_equal(paired.arrays[f"actual_{branch}"], np.column_stack((actual, actual.all(1))))
        np.testing.assert_array_equal(paired.arrays[f"expected_{branch}"], run.expected.numpy()[rows, visits])
        np.testing.assert_array_equal(paired.arrays["future_draws"], batch["draws"][rows, visits])


def test_explicit_last_visit_anchor_retains_probe_and_marks_absent_returns():
    model, head, batch = example()
    mask = np.zeros_like(batch["site"], dtype=bool)
    mask[2, -1] = True
    paired = fork.fork_batch(model, head, batch, mask=mask)
    rows = paired.arrays
    assert rows["old_visit"].tolist() == rows["new_visit"].tolist() == [-1]
    for branch in ("normal", "omit"):
        assert rows[f"actual_{branch}"].tolist() == [[-1, -1, -1]]
        assert np.isnan(rows[f"expected_{branch}"]).all()
        assert np.isfinite(rows[f"probe_{branch}"]).all()
    mask[2, 0] = True
    with pytest.raises(ValueError, match="at most one"):
        fork.fork_batch(model, head, batch, mask=mask)
