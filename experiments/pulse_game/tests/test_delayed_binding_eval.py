from dataclasses import dataclass

import numpy as np
import torch

from experiments.pulse_game import delayed_binding_eval as ev


def test_panel_pairs_private_assignments_and_balances_jitter_at_each_local_visit():
    _, table, tape, waits = ev.panel(ev.BIRTHS[0])
    for pair in ev.prior.flips(table):
        np.testing.assert_array_equal(tape[:, :, pair], tape)
        np.testing.assert_array_equal(waits[:, :, :, pair], waits)
    np.testing.assert_array_equal(waits[0], 0)
    np.testing.assert_array_equal(waits[2], 48)
    np.testing.assert_array_equal(np.sort(waits[1].reshape(-1, 4), axis=1),
                                  np.tile(ev.JITTER, (waits[1].size // 4, 1)))
    assert np.any(waits[1, 0, 0] != waits[1, 0, 1])


@dataclass(frozen=True)
class Pulses:
    h: torch.Tensor
    seen: torch.Tensor
    cursor: torch.Tensor


class Recorder:
    def advance(self, state, pulse, ticks):
        seen = state.seen.clone()
        for t in range(ticks):
            seen[torch.arange(len(seen)), state.cursor + t] = pulse
        return Pulses(state.h, seen, state.cursor + ticks)


def test_mixed_receipt_waits_only_add_blank_ticks_and_leave_real_routes_intact():
    scene = ev.sites.make_game([[0, 0, 0, 0, 0], [0, 0, 1, 1, 1], [3, 1, 1, 1, 0]])
    start = Pulses(torch.zeros(3, 1), torch.zeros(3, 56, 10), torch.zeros(3, dtype=torch.long))
    site, door = torch.tensor([1, 1, 0]), torch.tensor([0, 0, 1])
    waits = np.array([48, 0, 4])
    for hide in (False, True):
        final, route = ev.physical(Recorder(), start, scene, site, door, waits, hide=hide)
        _, reference = ev.sites.physical(start, scene, site, door, Recorder(), hide=hide)
        torch.testing.assert_close(route.door, reference.door)
        torch.testing.assert_close(route.room, reference.room)
        torch.testing.assert_close(route.endpoint, reference.endpoint)
        torch.testing.assert_close(route.paid, reference.paid)
        torch.testing.assert_close(final.cursor, torch.from_numpy(waits + 8))
        receipt = ev.world.senses(start, room=route.room) if hide else ev.world.senses(
            start, room=route.room, endpoint=route.endpoint, paid=route.paid,
        )
        for row, extra in enumerate(waits):
            torch.testing.assert_close(final.seen[row, 0], ev.world.senses(start, door=door)[row])
            torch.testing.assert_close(final.seen[row, 1:3], ev.world.senses(start, room=route.room)[row].expand(2, -1))
            assert not final.seen[row, 3:6 + extra].count_nonzero()
            torch.testing.assert_close(final.seen[row, 6 + extra:8 + extra], receipt[row].expand(2, -1))


def test_exact_motor_integration_uses_both_current_trial_branches():
    p = np.array([[.25, .1, .9], [.75, .9, .1]])
    np.testing.assert_allclose(ev.exact(p), [.3, .3])


def test_score_orients_switches_toward_the_current_site_and_preserves_denominators():
    table = np.array([[0, a, b, 0, 0, 0] for a in (0, 1) for b in (0, 1)])
    n = len(table)
    p = np.full((len(ev.PREFIXES), n, 3), .5)
    routes = np.zeros((len(ev.PREFIXES), n, 5))
    probes = np.full((len(ev.PROBES), 2, n, 3), .5)
    for i, path in enumerate(ev.PREFIXES):
        site = path[-1]
        door = table[:, 1 + site]
        if site in path[:-1]:
            p[i, :, 1:] = door[:, None]
            routes[i, :, 1] = door
    probes[1:, :, :, 1:] = table[:, 1:3].T[None, :, :, None]
    raw = {f"{time}/{mode}/{key}": arr for time in ev.TIMINGS for mode in ev.MODES
           for key, arr in (("p", p), ("r", routes), ("probe_p", probes))}
    metrics, counts = ev.score(raw, table)
    assert metrics["jitter/live/switch_conflict"] == 1
    assert metrics["jitter/live/switch_conflict_signed"] == 1
    assert metrics["jitter/live/switch_conflict_sampled"] == 1
    assert metrics["jitter/live/block_both"] == 1
    assert metrics["jitter/live/no_history"] == .5
    assert counts["jitter/live/switch_conflict"] == 40 * 2
    assert counts["jitter/live/block_both"] == 2 * 2
