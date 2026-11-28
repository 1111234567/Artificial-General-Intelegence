import json

import numpy as np

from experiments.pulse_game import two_site_data, two_site_data_audit as audit
from experiments.pulse_game.two_site_env import TwoSiteEnv


def example():
    sites = np.tile(np.asarray([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.uint8), (2, 1))
    visible = np.broadcast_to(np.array([[[0, 1]], [[1, 0]]], dtype=np.uint8), (2, 8, 2)).copy()
    best = visible.copy()
    best[:, 4:, 0] ^= 1
    return {
        "case_id": np.array([1, 2], dtype="<u8"),
        "family_id": np.array([3, 3], dtype="<u8"),
        "goal": np.array([0, 5], dtype=np.uint8),
        "site_flip": np.array([1, 0], dtype=np.uint8),
        "room_flip": np.array([1, 0], dtype=np.uint8),
        "site": sites, "best": best, "visual_best": visible,
        "draws": np.full((2, 8, 2), 0.3, dtype="<f4"),
        "starts": np.broadcast_to(np.array([12, 0], dtype="<u2"), (2, 8, 2)).copy(),
    }


def test_actual_taste_calibration_matches_independent_pulse_environment():
    arrays = example()
    metrics = audit.calibration(arrays)
    expected = {
        "first_unseen_site": (4, 0.5),
        "seen_same_local_map": (10, 1.0),
        "stale_before_current_receipt": (2, 0.0),
        "return_after_other_site_flip_receipt": (2, 1.0),
        "revisit_after_local_flip_receipt": (2, 1.0),
    }
    for scope, (count, acc) in expected.items():
        assert metrics[scope]["decision_count"] == count
        assert metrics[scope]["policies"]["private_feedback"]["accuracy"] == acc

    correct = 0
    for row in range(2):
        env = TwoSiteEnv({**arrays, "window": 16}, row)
        prompt = env.reset()
        memory = {}
        while prompt is not None:
            mark = int(prompt[0, 2:4].argmax())
            door = memory.get(mark, 0)
            state = env.step(door)
            chosen_door = int(state.feedback[0, :2].argmax())
            assert state.feedback[:, 8:10].sum() == 2
            paid_positive = bool(state.feedback[:, 8].any())
            assert state.reward == (1 if paid_positive else -1)
            memory[mark] = chosen_door ^ (not paid_positive)
            correct += paid_positive
            prompt = state.next_prompt
    assert correct == metrics["all_visits"]["policies"]["private_feedback"]["correct"]
    assert metrics["all_visits"]["policies"]["visible_endpoint"]["correct"] < correct


def test_canonical_schedule_catches_global_abstract_site_swap_and_sensory_relabel():
    arrays = example()
    site, starts = arrays["site"][0], arrays["starts"][0]
    actual, displayed = (audit.visit_truth(arrays, key)[0] for key in ("best", "visual_best"))
    first = audit.fingerprints(16, site, starts, 0, 0, 0, actual, displayed)
    abstract_swap = audit.fingerprints(16, site ^ 1, starts, 0, 1, 0, actual, displayed)
    room_label_swap = audit.fingerprints(16, site, starts, 0, 1, 1, actual, displayed)
    assert first == abstract_swap
    assert first[:2] == room_label_swap[:2]
    assert first[2] != room_label_swap[2]

    swapped = {key: value[:1].copy() for key, value in arrays.items()}
    original = {key: value[:1].copy() for key, value in arrays.items()}
    swapped["site"] ^= 1
    swapped["site_flip"] ^= 1
    swapped["best"] = swapped["best"][..., ::-1]
    swapped["visual_best"] = swapped["visual_best"][..., ::-1]
    swapped["family_id"] += 2
    swapped["case_id"] += 2
    swapped["draws"] += 0.05
    panels = {"train": {"s": (8, 16, original)}, "validation": {"s": (8, 16, swapped)}, "extension": {}}
    overlap, _ = audit.overlap_summary(panels)
    summary = overlap["between_split_intersections"]["train__validation"]
    assert summary["family_id"] == summary["motor_tape"] == 0
    assert summary["exact_stimulus"] == summary["normalized_stimulus"] == summary["canonical_schedule"] == 1


def test_tiny_panel_clean_then_rejects_corrupt_shards_before_statistics(tmp_path):
    root = tmp_path / "dataset"
    two_site_data.build(root, profile="tiny")
    valid = audit.audit_dataset(root)
    assert valid["status"] == "passed"
    assert valid["design"]["split_counts"]["train"]["retained_lives"] == 1536
    summaries = valid["design"]["indistinguishable_prefix_pairs"]["train/visits_12/window_16"]
    assert summaries["first_changed_receipt_pairs"] == 384
    assert summaries["first_visit_to_second_site_pairs"] == 768

    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf8"))
    first, second = manifest["splits"]["train"]["shards"][:2]
    first_path, second_path = (root / shard["path"] for shard in (first, second))
    first_path.write_bytes(b"deliberately corrupted NPZ")
    with np.load(second_path, allow_pickle=False) as container:
        arrays = {key: container[key] for key in container.files}
    arrays["room_flip"][0] ^= 1
    np.savez(second_path, **arrays)
    second["sha256"] = audit.file_digest(second_path)
    manifest_path.write_text(json.dumps(manifest), encoding="utf8")

    failed = audit.audit_dataset(root)
    assert failed["status"] == "failed"
    assert {r["error"] for r in failed["integrity"]["rejected_shards"]} == {
        "File SHA-256 mismatch", "Array SHA-256 mismatch",
    }
    assert failed["design"]["split_counts"]["train"]["retained_lives"] == 768
    assert first["scenario"] not in failed["scenarios"]["train"]
    assert second["scenario"] not in failed["scenarios"]["train"]
    assert failed["design"]["split_counts"]["validation"]["retained_lives"] == 1536
