import json
from types import SimpleNamespace

import numpy as np
import torch

from experiments.pulse_game import two_site_benchmark as bench
from experiments.pulse_game import two_site_return_schedule as schedules
from experiments.pulse_game import two_site_return_train as continuation
from .test_two_site_benchmark import data, networks


def test_paired_training_preserves_batch_order_and_saves_loadable_full_heads(tmp_path, monkeypatch):
    first = data(visits=2, window=16)
    second = dict(first, case_id=first["case_id"] + 2)
    calls = []

    def batches(split, batch_size, **kwargs):
        calls.append((split, batch_size, kwargs))
        yield first
        yield second

    class Immediate:
        def __init__(self, dataset):
            pass

        def apply(self, batch):
            # A schedule transformer can return a fresh batch. The trainer must use only its site table.
            return dict(batch, site=np.flip(batch["site"], axis=1).copy(), draws=1 - batch["draws"])

    for name, value in {"BATCH_SIZE": 2, "STEPS": 2, "MIDPOINT": 1, "LIVES": 4, "ACTIONS": 8}.items():
        monkeypatch.setattr(continuation, name, value)
    monkeypatch.setattr(schedules, "ReturnSchedule", Immediate)
    dataset = SimpleNamespace(manifest_sha256="manifest-hash", batches=batches,
                              manifest={"splits": {"train": {"lives": 4,
                                        "scenarios": {"mixed": {"lives": 4, "visits": 2}}}}})
    _, head = networks()

    def fresh_start(*_):
        fresh_model, fresh_head = networks()
        fresh_head.load_state_dict(head.state_dict())
        return fresh_model, fresh_head, "original-source-sha"

    monkeypatch.setattr(bench.fit, "load_final", fresh_start)
    benchmark_output = tmp_path / "ordinary.pt"
    benchmark = bench.train(dataset, benchmark_output, birth=732, batch_size=2, epochs=1, seed=11,
                            lr=.012, exploration=.12)
    visited_inputs = []
    run_lives = bench.run_lives

    def observed(model, head, batch, **kwargs):
        visited_inputs.append(batch)
        return run_lives(model, head, batch, **kwargs)

    monkeypatch.setattr(bench, "run_lives", observed)
    runs = {arm: continuation.train(dataset, tmp_path / arm, birth=732, seed=11, arm=arm)
            for arm in continuation.ARMS}
    assert calls == [("train", 2, {"shuffle_seed": 11})] * 3
    for native, immediate in zip(visited_inputs[:2], visited_inputs[2:], strict=True):
        assert all(immediate[key] is value for key, value in native.items() if key != "site")
        np.testing.assert_array_equal(immediate["site"], np.flip(native["site"], axis=1))

    native, immediate = (runs[arm]["training"] for arm in continuation.ARMS)
    assert native["ordered_case_ids_sha256"] == immediate["ordered_case_ids_sha256"]
    assert native["effective_sites_sha256"] == native["native_sites_sha256"] == immediate["native_sites_sha256"]
    assert immediate["effective_sites_sha256"] != immediate["native_sites_sha256"]
    assert (native["changed_lives"], immediate["changed_lives"], immediate["changed_visits"]) == (0, 4, 8)
    assert native["successes"] == benchmark["training"]["successes"]
    assert native["last_update"] == benchmark["training"]["last_update"]
    assert runs["native"]["warm_start"] == runs["immediate"]["warm_start"]

    for arm, report in runs.items():
        directory = tmp_path / arm
        assert json.loads((directory / "run.json").read_text()) == report
        assert {path: ckpt["updates"] for path, ckpt in report["checkpoints"].items()} == {
            "initial.pt": 0, "step1.pt": 1, "final.pt": 2,
        }
        for filename, checkpoint in report["checkpoints"].items():
            output = directory / filename
            assert bench.fit.digest(output) == checkpoint["sha256"]
            frozen_model, frozen_head, birth = bench.load_checkpoint(output, dataset)
            assert birth == 732 and not frozen_model.training and not frozen_head.training
            assert bench.fit.state_digest(frozen_head.state_dict()) == checkpoint["head_sha256"]
    ordinary = torch.load(benchmark_output, weights_only=True)
    assert bench.fit.state_digest(ordinary["head"]) == runs["native"]["head_sha256"]
