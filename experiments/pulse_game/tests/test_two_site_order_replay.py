from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.pulse_game import two_site_order_replay as replay


class SmallDataset:
    manifest_sha256 = "test-manifest"

    def batches(self, split, batch_size, *, shuffle_seed):
        assert split == "train" and batch_size == replay.BATCH_SIZE
        for offset in np.random.default_rng(shuffle_seed).permutation(4):
            yield dict(scenario="mixed", case_id=np.array([offset * 2, offset * 2 + 1], dtype=np.uint64))


@pytest.fixture
def dataset(monkeypatch):
    def load_final(birth, kind):
        assert birth == replay.BIRTH and kind == replay.benchmark.WARM_START
        model = torch.nn.Linear(1, 1).eval().requires_grad_(False)
        head = torch.nn.Linear(2, 2)
        head.inherited = torch.nn.Linear(1, 1)
        with torch.no_grad():
            for tensor in list(model.parameters()) + list(head.parameters()):
                tensor.fill_(.25)
        return model, head, "test-source"

    def run_lives(model, head, batch, *, exploration):
        assert exploration == replay.EXPLORATION
        ids = torch.tensor(batch["case_id"].astype(np.float32))
        model_out = model(ids[:, None])
        logits = head(torch.column_stack((ids, ids.flip((0,))))) + head.inherited(model_out)
        return SimpleNamespace(logp=torch.nn.functional.logsigmoid(logits),
                               paid=torch.tensor([[1., -1.], [-1., 1.]]))

    monkeypatch.setattr(replay.benchmark.fit, "load_final", load_final)
    monkeypatch.setattr(replay.benchmark, "run_lives", run_lives)
    return SmallDataset()


def test_resumed_update_matches_benchmark_and_adam_bits(dataset, tmp_path):
    seed = replay.SEEDS[0]
    original_path = tmp_path / "original.pt"
    replay.benchmark.train(dataset, original_path, birth=replay.BIRTH, batch_size=replay.BATCH_SIZE,
                           epochs=1, seed=seed, lr=replay.LR, exploration=replay.EXPLORATION)
    original = torch.load(original_path, map_location="cpu", weights_only=True)

    continuous = replay.initialize(dataset, seed)
    assert continuous.step == 0 and not continuous.optimizer.state
    results = [replay.train_step(continuous, batch) for _, batch in replay.step_batches(dataset, seed, stop=2)]
    path = replay.save_step(continuous, [], tmp_path)
    assert path.name == "step-002.pt"
    with pytest.raises(FileExistsError):
        replay.save_step(continuous, [], tmp_path)
    resumed = replay.load_step(dataset, seed, 2, tmp_path)
    assert resumed.step == 2

    for _, batch in replay.step_batches(dataset, seed, start=2, stop=4):
        result = replay.train_step(continuous, batch)
        results.append(result)
        assert replay.train_step(resumed, batch) == result
    for name, tensor in resumed.head.state_dict().items():
        assert replay.tensor_bit_equal(tensor, original["head"][name])
    for parameter, reference in zip(resumed.live, continuous.live, strict=True):
        adam = resumed.optimizer.state[parameter]
        for name, tensor in continuous.optimizer.state[reference].items():
            assert replay.tensor_bit_equal(adam[name], tensor)
    assert sum(result.successes for result in results) == original["training"]["successes"]
    assert results[-1].loss == original["training"]["last_update"]["loss"]


def test_batch_identity_observes_order_and_bit_comparison_observes_signed_zero(dataset):
    seed = replay.SEEDS[0]
    batches = list(replay.step_batches(dataset, seed, stop=4))
    for (step, batch), (other_step, other_batch) in zip(
            batches[1:], replay.step_batches(dataset, seed, start=1, stop=4), strict=True):
        assert step == other_step
        assert replay.batch_identity(batch) == replay.batch_identity(other_batch)
        assert replay.batch_identity(batch) != replay.batch_identity(dict(batch, case_id=batch["case_id"][::-1]))
    assert not replay.tensor_bit_equal(torch.tensor(0.), torch.tensor(-0.))
    assert replay.tensor_bit_equal(torch.tensor(float("nan")), torch.tensor(float("nan")))
