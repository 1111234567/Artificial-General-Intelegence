from dataclasses import fields

import torch

from experiments.pulse_game import wait_curriculum_transfer as transfer
from experiments.pulse_game import demand_recall_model as circuit
from experiments.pulse_game import double_visit_world as world


def test_placement_preserves_duration_and_shows_identical_physical_observations():
    model=circuit.RecallGraph(731).requires_grad_(False)
    episode=world.scenes(17961,4)
    actual=transfer.placement(model,episode)
    _,physical=world.history(model,episode,return_receipts=True)
    zero=torch.zeros_like(physical.inputs[0])
    first=2*world.VISIT_TICKS+world.INSPECTION_TICKS
    def pause(ticks):
        return zero.unsqueeze(0).expand(ticks,-1,-1)
    schedules={
        "before":(pause(48),physical.inputs),
        "between":(physical.inputs[:first],pause(48),physical.inputs[first:]),
        "goal":(physical.inputs,pause(48)),
        "split":(physical.inputs[:first],pause(24),physical.inputs[first:],pause(24)),
    }
    for name,segments in schedules.items():
        replay=torch.cat(segments)
        assert len(replay)==world.HISTORY_TICKS+48
        expected=transfer.advance_tape(model,model.start(len(episode)),replay)
        for field in fields(expected):
            torch.testing.assert_close(getattr(expected,field.name),getattr(actual[name],field.name),rtol=0,atol=0)


def test_same_time_matrix_and_address_fork_is_an_exact_read():
    model=circuit.RecallGraph(733)
    with torch.no_grad():model.recall_output.copy_(torch.eye(world.REGION))
    model.requires_grad_(False)
    e=world.scenes(9013,4)
    ready=world.prepare(model,e);q=torch.ones(len(e),dtype=torch.long)
    native=circuit.try_side(model,ready,q)
    y=native.read
    raw=torch.nn.functional.linear(torch.bmm(y.matrix,y.address[:,:,None]).squeeze(2),model.recall_output)*y.gate
    same=circuit.try_side(model,ready,q,mode="current",current_override=raw)
    assert raw.count_nonzero()>0
    for field in fields(same.final):
        torch.testing.assert_close(getattr(same.final,field.name),getattr(native.final,field.name),atol=0,rtol=0)
