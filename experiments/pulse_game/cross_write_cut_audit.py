"""Independently replay archived cut endpoints on the held-out scored rows."""

import json

import numpy as np
import torch

from . import cross_write_cut as cut, receipt_order_eval as evaluation, receipt_order_fork as fork


@torch.inference_mode()
def verify(birth, data):
    model, head, checkpoint = evaluation.load(cut.KIND, birth)
    scene, table, draws, shown, timings = cut.held_out_panel(birth)
    path = cut.DATA / data["archive"]
    assert evaluation.DIGEST(path) == data["sha256"]
    prefixes = sorted({p[:i] for p in cut.CANONICAL for i in range(1, len(p) + 1)}, key=lambda p: (len(p), p))
    checked = 0
    max_error = 0.
    with np.load(path) as archive:
        arms = archive["arms"].tolist()
        np.testing.assert_array_equal(archive["checkpoint"], checkpoint)
        np.testing.assert_array_equal(archive["draws"], draws)
        np.testing.assert_array_equal(archive["table"], table)
        np.testing.assert_array_equal(archive["shown"], shown)
        for label, (window, starts) in timings.items():
            np.testing.assert_array_equal(archive[f"starts/{label}"], starts)
            states = {(): (model.start(len(scene)), *head.start(len(scene)))}
            for prefix in prefixes:
                current = prefix[-1]
                occurrence = prefix[:-1].count(current)
                place = torch.full((len(scene),), current, dtype=torch.long)
                visit = cut.actual_visit(model, head, states[prefix[:-1]], scene, place, draws[current, occurrence],
                                         torch.from_numpy(shown), starts[current, occurrence], window)
                states[prefix] = visit.final
                if prefix not in cut.CANONICAL:
                    continue
                branch = f"{label}/{evaluation.order_name(prefix)}"
                scope = archive[f"{branch}/rows"]
                expected_scope = np.flatnonzero((table[:, 1] != table[:, 2]) & (shown[:, 1-current] == table[:, 1+current]))
                np.testing.assert_array_equal(scope, expected_scope)
                idx = torch.from_numpy(scope).repeat(len(arms))
                own_scene = scene.select(idx)
                state = fork.tiled_state(visit.state, idx)
                trace = visit.trace[:, idx]
                masks, each = cut.cut_masks(starts[current, occurrence], window)
                masks.update(each)
                m = torch.cat([cut.slow_endpoint(visit, masks[arm])[scope] for arm in arms], 0)
                results = []
                for site in (1 - current, current):
                    number = prefix.count(site)
                    target = torch.full((len(idx),), site, dtype=torch.long)
                    attempts = draws[site, number, idx]
                    positions = starts[site, min(number, 2), idx.numpy()]
                    _, _, _, replay, pulses = evaluation.actual_visit(
                        model, head, state, trace, m, own_scene, target, attempts, torch.from_numpy(shown[idx]),
                        positions, window, False,
                    )
                    evaluation.verify_route(table[idx], shown[idx], site, attempts.numpy(), positions, window,
                                            False, replay, pulses)
                    gold = table[idx, 1 + site]
                    right = np.where(gold, replay[:, 0], 1 - replay[:, 0])
                    results.append((right, replay[:, 7] > 0))
                (old, old_door), (new, new_door) = results
                replayed = np.stack((old, new, old*new, old_door, new_door, old_door & new_door), -1)
                replayed = replayed.reshape(len(arms), len(scope), len(cut.METRICS))
                reference = archive[f"{branch}/values"]
                np.testing.assert_allclose(replayed[..., :3], reference[..., :3], atol=4e-6, rtol=0)
                np.testing.assert_array_equal(replayed[..., 3:], reference[..., 3:])
                max_error = max(max_error, float(np.max(np.abs(reference[..., :3]-replayed[..., :3]))))
                checked += 2 * len(arms) * len(scope)
    return dict(replayed_routes=checked, max_expected_error=max_error, checkpoint=checkpoint)


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    source = cut.EVIDENCE / "cut-confirmation.json"
    result = json.loads(source.read_text(encoding="utf8"))["by_birth"]
    by_birth = {str(birth): verify(birth, result[str(birth)]) for birth in cut.DISCOVERY}
    evaluation.store._write_json(cut.EVIDENCE / "cut-replay-audit.json", dict(
        source=evaluation.DIGEST(__file__), confirmation=evaluation.DIGEST(source), by_birth=by_birth,
    ))
    print(by_birth)


if __name__ == "__main__":
    main()
