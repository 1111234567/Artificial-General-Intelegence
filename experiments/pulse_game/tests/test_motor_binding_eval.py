import numpy as np

from experiments.pulse_game import motor_binding_eval as ev


def test_fresh_tapes_pair_both_private_assignments():
    _, table, tape = ev.panel(ev.BIRTHS[0])
    assert len(table) == 384
    for idx, changed in enumerate(ev.flips(table), 1):
        paired = table.copy()
        paired[:, idx] ^= 1
        np.testing.assert_array_equal(table[changed], paired)
        np.testing.assert_array_equal(tape[:, :, changed].numpy(), tape.numpy())
    assert not np.array_equal(ev.panel(ev.BIRTHS[1])[2].numpy(), tape.numpy())


def test_joint_and_signed_cue_identify_context_specific_behavior():
    _, table, tape = ev.panel(ev.BIRTHS[0])
    right = tape[:, 4, :, 1].numpy() < .5
    zero_hist = np.stack((tape[:, 4, :, 0].numpy() < .5, right), axis=-1)
    raw = {"design": table, "birth/probabilities": np.full((2, 384, 3), .5), "birth/choices": zero_hist}
    best = table[:, 1:3].T
    paths = np.asarray(ev.ORDERS)
    samples = np.stack([
        [tape[site, order[:n].count(site), :, 1].numpy() < .5 for n, site in enumerate(order)]
        for order in ev.ORDERS])
    paid = np.where(samples == best[paths], 1, -1)
    for mode in ev.MODES:
        raw[f"{mode}/A3B3/probabilities"] = np.full((20, 6, 384, 3), .5)
        raw[f"{mode}/A3B3/receipts"] = np.repeat(paid[..., None], 5, axis=-1)
        for name in ev.BLOCK_NAMES:
            raw[f"{mode}/{name}/probabilities"] = (raw["birth/probabilities"] if mode == "hidden" else
                                                    np.repeat(best[..., None], 3, axis=-1))
            raw[f"{mode}/{name}/choices"] = (zero_hist if mode == "hidden" else
                                              np.stack((zero_hist[..., 0], best), axis=-1))
    values, counts = ev.measures(raw)
    assert counts["dual/A4B4/conflict"] == 192
    assert counts["switch/switch-return/conflict"] > 0
    assert values["no-history/actual/dual/initial/all/both"] == .25
    assert values["hidden/expected/dual/A4B4/conflict/cue-gain"] == 0.
    assert values["live/expected/dual/A4B4/conflict/cue-gain"] == 1.
    assert values["live/expected/dual/A4B4/agree/cue-gain"] == 0.
    assert values["live/actual/dual/B4A4/conflict/both"] == 1.


def test_try_and_action_probabilities_are_integrated():
    p = np.array([[.25, .1, .9], [.75, .1, .9]])
    np.testing.assert_allclose(ev.right_probability(p), [.3, .7])
