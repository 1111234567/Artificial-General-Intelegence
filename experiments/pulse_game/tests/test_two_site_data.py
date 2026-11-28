from pathlib import Path
from shutil import copytree

import numpy as np
import pytest

from experiments.pulse_game import two_site_data as data


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    root = tmp_path_factory.mktemp("two-site-data") / "tiny"
    data.build(root, profile="tiny")
    return root


def test_build_replays_and_reuses_exact_artifact(corpus, tmp_path):
    rebuilt = tmp_path / "repeat"
    data.build(rebuilt, profile="tiny")
    expected = data.Dataset(corpus)
    actual = data.Dataset(rebuilt)
    assert data.verify(rebuilt) == expected.manifest
    assert actual.manifest_sha256 == expected.manifest_sha256
    before = (rebuilt / "manifest.json").stat().st_mtime_ns
    assert data.build(rebuilt, profile="tiny") == actual.manifest
    assert (rebuilt / "manifest.json").stat().st_mtime_ns == before
    with pytest.raises(ValueError, match="Refusing to replace"):
        data.build(rebuilt, profile="full")


def test_build_resumes_after_interrupt_without_publishing_partial_tree(monkeypatch, tmp_path):
    root = tmp_path / "interrupted"
    write = data._atomic_file

    def stop_at_second_shard(path, *args):
        if path.name == "stable_fixed_misleading-000.npz":
            raise RuntimeError("interrupted")
        write(path, *args)

    with monkeypatch.context() as edit:
        edit.setattr(data, "_atomic_file", stop_at_second_shard)
        with pytest.raises(RuntimeError, match="interrupted"):
            data.build(root, profile="tiny")
    assert not root.exists()
    stage = root.with_name(f".{root.name}.building")
    prior = stage / "train" / "stable_truthful-000.npz"
    before = prior.stat().st_mtime_ns
    data.build(root, profile="tiny")
    data.verify(root)
    assert (root / prior.relative_to(stage)).stat().st_mtime_ns == before
    assert not stage.exists()


def test_corruption_is_rejected_by_reader_and_builder(corpus, tmp_path):
    root = Path(copytree(corpus, tmp_path / "corrupted"))
    dataset = data.Dataset(root)
    shard = dataset.manifest["splits"]["train"]["shards"][0]
    path = root / shard["path"]
    mutated = path.read_bytes() + b"corruption"
    path.write_bytes(mutated)
    with pytest.raises(ValueError, match="byte hash differs"):
        next(dataset.batches("train", 16, scenarios=shard["scenario"]))
    with pytest.raises(ValueError, match="byte hash differs"):
        data.verify(root)
    with pytest.raises(ValueError, match="byte hash differs"):
        data.build(root, profile="tiny")
    assert path.read_bytes() == mutated


def test_batches_are_complete_repeatable_and_distinct_within_family(corpus):
    dataset = data.Dataset(corpus)

    def read(seed):
        return list(dataset.batches("validation", 31, shuffle_seed=seed))

    first, exact, different = read(13), read(13), read(14)
    case = np.concatenate([row["case_id"] for row in first])
    expected = dataset.manifest["splits"]["validation"]["lives"]
    assert len(case) == len(np.unique(case)) == expected
    for a, b in zip(first, exact, strict=True):
        assert a["scenario"] == b["scenario"]
        assert a["window"] == b["window"] == 16
        assert len(a["family_id"]) == len(np.unique(a["family_id"]))
        for name in data.ARRAY_SCHEMA:
            np.testing.assert_array_equal(a[name], b[name])
    another = np.concatenate([row["case_id"] for row in different])
    np.testing.assert_array_equal(np.sort(case), np.sort(another))
    assert not np.array_equal(case, another)


def test_extension_paired_clocks_and_rule_changes(corpus):
    dataset = data.Dataset(corpus)

    def read(scenario):
        batches = list(dataset.batches("extension", 256, scenarios=scenario))
        return {key: np.concatenate([batch[key] for batch in batches]) for key in data.ARRAY_SCHEMA}

    for visits in (24, 48):
        short = read(f"horizon_{visits}_repeated_persistent_conflict")
        long = read(f"long_wait_{visits}_repeated_persistent_conflict")
        for name in ("family_id", "site", "goal", "site_flip", "room_flip", "best", "visual_best", "draws"):
            np.testing.assert_array_equal(short[name], long[name])
        np.testing.assert_array_equal(long["starts"], np.choose(short["starts"] // 6, (0, 20, 46)))
        mismatches = short["best"] != short["visual_best"]
        assert np.all(mismatches.sum(axis=2) == 1)
        assert np.all(mismatches == mismatches[:, :1])
        changes = np.any(np.diff(short["best"], axis=1), axis=2)
        assert np.all(changes.sum(axis=1) == 3)
        assert len(np.unique(changes, axis=0)) > 1
