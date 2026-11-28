import torch

from experiments.pulse_game import demand_recall_cross as check
from experiments.pulse_game import demand_recall_model as model
from experiments.pulse_game import double_visit_world as world


def test_key_donors_cannot_reveal_the_value_of_either_tested_door():
    scenes,_,_=world.panel()
    pairs=world.first_observation_pairs(scenes)[:4]
    e=scenes[pairs.flatten()]
    for mirrored in (False,True):
        neutral=check.key_episode(e,mirrored)
        truth=world.oracle(neutral)
        assert truth.payoffs.count_nonzero()==0
        assert torch.equal(neutral.door_rooms,check.swap_members(neutral.door_rooms))
        assert torch.equal(neutral.observed_endpoints,check.swap_members(neutral.observed_endpoints))
        assert torch.equal(neutral.door_rooms.gather(1,neutral.visit_order),
                           e.door_rooms.gather(1,e.visit_order))
        assert torch.equal(check.door_of(neutral,e.inspected_rooms[:,0]),
                           (1-check.door_of(e,e.inspected_rooms[:,0])) if mirrored else check.door_of(e,e.inspected_rooms[:,0]))


def test_content_address_interaction_and_dose_control():
    graph=model.RecallGraph(731)
    with torch.no_grad():graph.recall_output.copy_(torch.eye(20))
    identity=torch.eye(20)[None]
    key0=identity[:,0];key1=identity[:,1]
    a=2*identity;b=identity.clone()
    b[:,0,0]=-2
    natural,matched,error=check.currents(graph,(a,b),(key0,key1),torch.ones(1,1))
    assert error.max()<1e-6
    assert natural[0,0,0,0]-natural[0,1,0,0]==4
    assert (matched[0,0]-matched[0,1]).norm().item()==(matched[1,0]-matched[1,1]).norm().item()
    # With a fixed matrix the history contrast vanishes for both keys exactly.
    same,_,_=check.currents(graph,(b,b),(key0,key1),torch.ones(1,1))
    assert torch.equal(same[:,0],same[:,1])
