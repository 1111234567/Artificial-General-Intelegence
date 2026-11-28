import torch

from experiments.pulse_game.learning_fork_single_audit import first_different


def test_audit_detects_first_changed_training_batch_not_later_stochastic_consequences():
    original=[torch.tensor([[i, 0]]) for i in range(4)]
    replay=[x.clone() for x in original]
    assert first_different(original,replay) is None
    replay[2][0,1]=1
    replay[3][0,1]=1
    assert first_different(replay,original)==2
