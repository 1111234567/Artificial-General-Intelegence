import numpy as np
import pytest

from experiments.pulse_game import two_site_write_cue as cue
from experiments.pulse_game.reporting import two_site_write as study


def test_first_switch_rejects_cross_phase_outcome_and_drops_later_anchors(monkeypatch):
    sites = np.array([[0,1,0,1,0,0,1,0]])
    best = np.zeros((1,8,2), dtype=int)
    best[:,2:5,0] = 1
    batch = dict(site=sites, best=best, visual_best=best.copy(), starts=best.copy(), draws=best.copy())
    eligible = np.zeros_like(sites, dtype=bool)
    eligible[:,[2,5]] = True
    monkeypatch.setattr(study.bench, "metric_masks", lambda batch,dual: {"dual_probe":eligible})
    truncated, mask = study.first_reversal(batch)
    assert truncated["site"].shape == (1,5)
    assert np.flatnonzero(mask).tolist() == [2]
    best[0,4,0] = 0
    with pytest.raises(ValueError, match="Another rule change"):
        study.first_reversal(batch)


def test_site_decoder_classifies_a_single_question_in_unseen_families():
    families = np.repeat(np.arange(15),4)
    features = np.broadcast_to([[0.,1.],[1.,0.]],(len(families),2,2)).copy()
    assert cue.crossfit(features,families)["accuracy"] == 1.
    features[:,1] = features[:,0]
    assert cue.crossfit(features,families)["accuracy"] == .5
