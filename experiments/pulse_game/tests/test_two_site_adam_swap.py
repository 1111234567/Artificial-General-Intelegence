from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.pulse_game import two_site_adam_swap as swap


class SmallDataset:
    manifest_sha256 = "test-manifest"

    def batches(self, split, batch_size, *, shuffle_seed):
        assert split == "train" and batch_size == 4
        for index in np.random.default_rng(shuffle_seed).permutation(8):
            yield dict(scenario="mixed", case_id=np.arange(index * 4, index * 4 + 4, dtype=np.uint64),
                       site=np.zeros((4, 2), dtype=np.uint8))


@pytest.fixture
def histories(monkeypatch, tmp_path):
    def load_final(birth, kind):
        assert birth == swap.replay.BIRTH and kind == swap.bench.WARM_START
        model = torch.nn.Linear(1, 1).eval().requires_grad_(False)
        head = torch.nn.Linear(2, 2)
        head.inherited = torch.nn.Linear(1, 1)
        with torch.no_grad():
            for tensor in (*model.parameters(), *head.parameters()):
                tensor.fill_(.02)
        return model, head, "test-warm-start"

    def run_lives(model, head, batch, *, exploration):
        assert exploration == swap.replay.EXPLORATION
        ids = torch.tensor(batch["case_id"].astype(np.float32))
        logits = head(torch.column_stack((ids, ids.flip((0,))))) + head.inherited(model(ids[:, None]))
        paid = (logits > logits.mean(0)).float().mul(2).sub(1)
        return SimpleNamespace(logp=torch.nn.functional.logsigmoid(logits), paid=paid)

    monkeypatch.setattr(swap, "START", 2)
    monkeypatch.setattr(swap, "END", 4)
    monkeypatch.setattr(swap, "STOP", 8)
    monkeypatch.setattr(swap, "CHECKPOINT_STEPS", (2, 4, 5, 8))
    monkeypatch.setattr(swap.replay, "BATCH_SIZE", 4)
    monkeypatch.setattr(swap.bench.fit, "load_final", load_final)
    monkeypatch.setattr(swap.bench, "run_lives", run_lives)
    dataset = SmallDataset()
    sources, evidence = tmp_path / "sources", tmp_path / "proofs"
    anchors = {}
    for label, seed in swap.SEEDS.items():
        state = swap.replay.initialize(dataset, seed)
        tape = list(swap.replay.step_batches(dataset, seed, stop=8))
        for _, batch in tape[:2]:
            swap.replay.train_step(state, batch)
        path = swap.replay.save_step(state, [], sources)
        anchors[label] = path
        swap.write_json(evidence / f"replay-{seed}.json", dict(
            format=swap.replay.FORMAT, birth=swap.replay.BIRTH, seed=seed,
            manifest_sha256=dataset.manifest_sha256, warm_start=state.warm_start,
            checkpoints=[dict(step=2, path=str(path.relative_to(sources)), sha256=swap.bench.fit.digest(path))],
            verified=True, matches=dict(head=True, body=True),
            updates=[dict(step=step, scenario=batch["scenario"], case_ids_sha256=swap.replay.batch_identity(batch))
                     for step, batch in tape],
        ))
    return dataset, sources, evidence, anchors


def test_head_and_both_moments_are_sourced_independently(histories):
    dataset, sources, evidence, paths = histories
    cases = {label: torch.load(path, weights_only=True) for label, path in paths.items()}
    setup = swap.setup(dataset, swap.Case("02", "01", "02"), sources, evidence)
    state, tape, spec, names = setup
    assert swap.fork.exact(state.head.state_dict(), cases["02"]["head"])
    assert spec["optimizer_parameters"][0]["name"] == "weight"
    assert not swap.fork.exact(cases["01"]["optimizer"], cases["02"]["optimizer"])
    actual = state.optimizer.state_dict()["state"]
    for index in names:
        assert swap.fork.exact(actual[index]["exp_avg"], cases["01"]["optimizer"]["state"][index]["exp_avg"])
        assert swap.fork.exact(actual[index]["exp_avg_sq"], cases["02"]["optimizer"]["state"][index]["exp_avg_sq"])
        assert actual[index]["step"].item() == 2
    swap.replay.train_step(state, tape[0][1])
    for source, path in paths.items():
        assert swap.fork.exact(torch.load(path, weights_only=True), cases[source])


def test_reordered_window_and_replay_tape_verification(histories):
    dataset, sources, evidence, _ = histories
    original, original_meta = swap.training_tape(dataset, swap.Case("01", "02", "02"))
    seed = next(seed for seed in swap.PERMUTATION_SEEDS if np.random.default_rng(seed).permutation(2)[0] == 1)
    reordered, reordered_meta = swap.training_tape(dataset, swap.Case("02", "02", "02", seed))
    assert [step for step, _ in reordered] == [4, 3, 5, 6, 7, 8]
    for (_, expected), (_, actual) in zip(original[2:], reordered[2:], strict=True):
        assert swap.replay.batch_identity(actual) == swap.replay.batch_identity(expected)
    assert original_meta["ordered_suffix_ids_sha256"] == reordered_meta["ordered_suffix_ids_sha256"]
    assert original_meta["ordered_block_ids_sha256"] != reordered_meta["ordered_block_ids_sha256"]
    path = evidence / f"replay-{swap.FUTURE_SEED}.json"
    proof = swap.read_json(path)
    proof["updates"][4]["case_ids_sha256"] = "changed"
    path.unlink()
    swap.write_json(path, proof)
    with pytest.raises(ValueError, match="original step 5"):
        swap.setup(dataset, swap.Case("01", "02", "02"), sources, evidence)


@pytest.mark.parametrize("corruption,match", [("age", "age"), ("settings", "hyperparameters"),
                                             ("shape", "exp_avg"), ("hash", "provenance")])
def test_reject_mismatched_donor_state(histories, corruption, match):
    dataset, sources, evidence, paths = histories
    path = paths["02"]
    checkpoint = torch.load(path, weights_only=True)
    if corruption == "age":
        checkpoint["optimizer"]["state"][0]["step"].fill_(1)
    elif corruption == "settings":
        checkpoint["optimizer"]["param_groups"][0]["lr"] = .05
    elif corruption == "shape":
        checkpoint["optimizer"]["state"][0]["exp_avg"] = torch.zeros(1)
    else:
        checkpoint["head"]["weight"].fill_(.5)
    path.unlink()
    swap.fork.state_output(path, checkpoint)
    if corruption != "hash":
        proof_path = evidence / f"replay-{swap.SEEDS['02']}.json"
        proof = swap.read_json(proof_path)
        proof["checkpoints"][0]["sha256"] = swap.bench.fit.digest(path)
        proof_path.unlink()
        swap.write_json(proof_path, proof)
    with pytest.raises(ValueError, match=match):
        swap.setup(dataset, swap.Case("01", "02", "02"), sources, evidence)


def test_resume_and_measure_completed_branch(histories, monkeypatch, tmp_path):
    dataset, sources, evidence, _ = histories
    case = swap.Case("02", "01", "01")
    continuous, resumed = tmp_path / "continuous", tmp_path / "resumed"
    swap.train(dataset, case, continuous, sources, evidence)
    real_train = swap.replay.train_step

    def interrupted_train(state, batch):
        if state.step == 5:
            raise RuntimeError("interrupted")
        return real_train(state, batch)

    with monkeypatch.context() as interrupted:
        interrupted.setattr(swap.replay, "train_step", interrupted_train)
        with pytest.raises(RuntimeError, match="interrupted"):
            swap.train(dataset, case, resumed, sources, evidence)
    swap.train(dataset, case, resumed, sources, evidence)
    with pytest.raises(FileExistsError):
        swap.train(dataset, case, resumed, sources, evidence)
    for step in swap.CHECKPOINT_STEPS:
        left = torch.load(swap.checkpoint_path(continuous, step), weights_only=True)
        right = torch.load(swap.checkpoint_path(resumed, step), weights_only=True)
        assert swap.fork.exact(left, right)

    panel = SimpleNamespace(sample_sha256=swap.PANEL_SHA256, snapshots=852, lives=852, families=213)
    monkeypatch.setattr(swap.probe, "prepare_panel", lambda dataset: panel)
    monkeypatch.setattr(swap.probe, "score_panel", lambda model, head, panel: {"both_sites_expected": .3})
    scores = tmp_path / "scores.json"
    swap.measure(dataset, case, resumed, scores, sources, evidence)
    report = swap.read_json(scores)
    assert [row["step"] for row in report["measures"]] == [2, 4, 5, 8]
    assert report["training"]["totals"]["full_future"]["updates"] == 6
    assert report["training"]["totals"]["full_future"]["lives"] == 24
