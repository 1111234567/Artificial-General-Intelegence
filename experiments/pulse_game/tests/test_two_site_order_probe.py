from types import SimpleNamespace

import numpy as np
import torch

from experiments.pulse_game import two_site_benchmark as benchmark
from experiments.pulse_game import two_site_order_probe as probe
from experiments.pulse_game.tests.test_two_site_benchmark import data, networks


def test_truncated_probe_matches_benchmark_on_the_same_receipts():
    model, head = networks()
    head.eval().requires_grad_(False)
    batch = data(visits=6, window=16)
    batch["site"][1] = batch["site"][0]
    batch["best"][:] = 1
    batch["best"][0, 2:, 0] = 0
    batch["best"][1, 3:, 1] = 0
    mask = benchmark.metric_masks(batch, dual=True)["dual_probe"]
    np.testing.assert_array_equal(np.argwhere(mask), [[0, 2], [1, 3]])
    dataset = SimpleNamespace(batches=lambda *_: iter((batch,)), manifest_sha256="fixture")

    with torch.inference_mode():
        expected = benchmark.run_lives(model, head, batch, integrate=True, dual_mask=mask).dual.numpy()[mask]
    for preserve_batches, live_visits in ((False, 7), (True, 8)):
        panel = probe.prepare_panel(dataset, preserve_batches=preserve_batches)
        assert panel.lived_visits == live_visits
        report = probe.score_panel(model, head, panel, keep_snapshots=True)
        np.testing.assert_array_equal(report["snapshot_ids"], [[20, 10, 2], [21, 11, 3]])
        np.testing.assert_array_equal(report["snapshot_scenarios"], ["mixed", "mixed"])
        scores = report["snapshot_scores"]
        np.testing.assert_allclose(scores[:, :3], expected, rtol=0, atol=0 if preserve_batches else 5e-7)
        np.testing.assert_allclose(scores[:, 3], scores[:, 0] + scores[:, 1] - 2 * scores[:, 2], atol=1e-7)


def test_effective_read_is_the_gradient_through_all_query_writes():
    _, head = networks()
    random = torch.Generator().manual_seed(28)
    inputs = torch.randn(15, 4, 10, generator=random)
    trace = torch.randn(1, 4, 8, generator=random)
    memory = torch.randn(4, 2, generator=random, requires_grad=True)
    _, updated, (keys, _, logits) = head.run(trace, memory, inputs, None)
    gradient = torch.autograd.grad((keys[-1] * updated).sum(), memory)[0]
    torch.testing.assert_close(probe.effective_read(head, keys, logits), gradient, rtol=1e-6, atol=1e-7)
