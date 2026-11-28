import json

import numpy as np
import pytest
import torch

from experiments.pulse_game import two_site_benchmark as benchmark
from experiments.pulse_game import two_site_order_memory as assay

from .test_two_site_benchmark import data, networks


@torch.inference_mode()
def test_intervention_enters_each_official_probe_once_and_leaves_body_intact(monkeypatch):
    model, head = networks()
    batch = data()
    original = benchmark.run_lives(model, head, batch)
    trace, memory = original.trace.clone(), original.memory.clone()
    scene = benchmark.ev.SITES.make_game(np.column_stack(
        (batch["goal"], batch["best"][:, -1], batch["site_flip"], batch["room_flip"]),
    ))
    changed = torch.as_tensor(batch["site"][:, -1], dtype=torch.long)
    body_before = {name: value.clone() for name, value in vars(original.state).items()}
    calls, head_calls = [], []
    natural_probe = benchmark.probe_sites
    natural_run = head.run

    def capture_probe(model, head, state, trace, memory, scene, changed):
        assert state is original.state
        calls.append((trace.clone(), memory.clone()))
        return natural_probe(model, head, state, trace, memory, scene, changed)

    def capture_head(trace, memory, inputs, activity, mode="natural"):
        assert mode == "natural" and activity is None
        trace_out, memory_out, details = natural_run(trace, memory, inputs, activity, mode)
        head_calls.append((trace.clone(), memory.clone(), trace_out, memory_out))
        return trace_out, memory_out, details

    expected = natural_probe(model, head, original.state, trace, memory, scene, changed)
    monkeypatch.setattr(benchmark, "probe_sites", capture_probe)
    monkeypatch.setattr(head, "run", capture_head)
    values = assay.probe_interventions(model, head, original.state, trace, memory, scene, changed)
    assert values.shape == (len(scene), 16)
    torch.testing.assert_close(values[:, :3], expected, rtol=0, atol=0)
    assert len(calls) == 4 and len(head_calls) == 8
    for condition, ((probe_trace, probe_memory), (trace_reset, coefficient_reset)) in enumerate(zip(
        calls, ((False, False), (False, True), (True, False), (True, True)), strict=True,
    )):
        expected_trace = torch.zeros_like(trace) if trace_reset else trace
        expected_memory = torch.zeros_like(memory) if coefficient_reset else memory
        torch.testing.assert_close(probe_trace, expected_trace, rtol=0, atol=0)
        torch.testing.assert_close(probe_memory, expected_memory, rtol=0, atol=0)
        for z_start, m_start, z_end, m_end in head_calls[2 * condition:2 * condition + 2]:
            torch.testing.assert_close(z_start, expected_trace, rtol=0, atol=0)
            torch.testing.assert_close(m_start, expected_memory, rtol=0, atol=0)
            assert (z_end - z_start).abs().sum() > 0 and (m_end - m_start).abs().sum() > 0
    torch.testing.assert_close(original.trace, trace, rtol=0, atol=0)
    torch.testing.assert_close(original.memory, memory, rtol=0, atol=0)
    for name, value in body_before.items():
        torch.testing.assert_close(getattr(original.state, name), value, rtol=0, atol=0)


def test_reference_check_detects_score_and_denominator_drift(tmp_path):
    path = tmp_path / "reference.json"
    checkpoint = {"birth": 732, "sha256": "checkpoint"}
    natural = dict(zip(assay.SCORES[:3], (.5, .7, .35), strict=True))
    support = dict(snapshots=852, lives=852, families=213)
    path.write_text(json.dumps(dict(
        format=benchmark.REPORT_FORMAT, split="validation", manifest_sha256="manifest", checkpoint=checkpoint,
        dual_probe=dict(true_map_agreement=dict(opposite_best_doors={**support, **natural})),
    )), encoding="utf8")
    result = assay.check_reference(path, "manifest", checkpoint, natural, **support)
    assert result["exact"]
    with pytest.raises(ValueError, match="families differs"):
        assay.check_reference(path, "manifest", checkpoint, natural, **dict(support, families=1))
    with pytest.raises(ValueError, match="Natural validation probabilities differ"):
        assay.check_reference(path, "manifest", checkpoint, dict(natural, old_site_expected=.6), **support)
