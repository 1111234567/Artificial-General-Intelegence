import numpy as np

from experiments.pulse_game import two_site_write_specificity as audit


def test_blank_control_stays_in_window_and_breaks_distance_ties_toward_earlier_ticks():
    post = np.zeros((16, 3, 10))
    starts = np.array([[0, 4], [4, 0], [6, 4]])
    for row, (visual, taste) in enumerate(starts):
        post[6 + visual:8 + visual, row, 5] = 1
        post[6 + taste:8 + taste, row, 8 + row % 2] = 1
    post[6:, 2, 0] = 1

    taste, blank, offset, found = audit.receipt_masks(post, starts)

    np.testing.assert_array_equal(taste.sum(axis=0), [2, 2, 2])
    np.testing.assert_array_equal(found, [True, True, False])
    np.testing.assert_array_equal(offset[found], [-2, 2])
    np.testing.assert_array_equal(np.nonzero(blank), ([8, 8, 9, 9], [0, 1, 0, 1]))
    assert np.all(post[blank] == 0)


def test_sequential_skip_and_effective_read_match_known_ordered_update():
    initial = np.array([[2., -1.]])
    key = np.array([[[1., 0.]], [[0.6, 0.8]], [[0., 1.]]])
    gain = np.array([[0.5], [0.25], [0.5]])
    value = np.array([[6.], [2.], [5.]])

    natural = audit.sequential(initial, key, gain, value, np.zeros_like(gain, dtype=bool))
    omitted = audit.sequential(initial, key, gain, value, np.array([[False], [True], [False]]))
    reader, offset = audit.read_affine(key, gain, value)

    np.testing.assert_allclose(natural, [[4.06, 2.04]], rtol=0., atol=1e-12)
    np.testing.assert_allclose(omitted, [[4., 2.]], rtol=0., atol=1e-12)
    np.testing.assert_allclose(np.sum(reader * initial, axis=-1) + offset, [2.04], rtol=0., atol=1e-12)


def test_old_read_projection_removes_only_the_parallel_component():
    natural = np.array([[2., 3.], [4., -2.]])
    hold = np.array([[1., 0.], [1., 1.]])
    reader = np.array([[0., 2.], [0., 0.]])

    projected = audit.project_against_old_read(natural, hold, reader)

    np.testing.assert_array_equal(projected, [[2., 0.], [4., -2.]])
    np.testing.assert_array_equal(np.sum(reader * (projected - hold), axis=-1), [0., 0.])
