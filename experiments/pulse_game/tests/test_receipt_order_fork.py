import numpy as np
import torch

from experiments.pulse_game import receipt_order_fork as fork


def test_direction_training_holds_reward_clock_and_distance_fixed():
    train = fork.direction
    for birth in train.fit.BIRTHS:
        before = [train.times(birth, i, "endpoint_first") for i in range(1, 5)]
        after = [train.times(birth, i, "taste_first") for i in range(1, 5)]
        for (e0, r0), (e1, r1) in zip(before, after, strict=True):
            np.testing.assert_array_equal(r0,r1)
            np.testing.assert_array_equal(r0-e0,e1-r1)
            assert np.isin(r0-e0,[3,5]).all()
        assert set(zip(np.array(before)[:,1,0], np.array(before)[:,1,0]-np.array(before)[:,0,0]))==set(train.CELLS)


def test_replacing_the_display_changes_only_the_endpoint_sensory_port():
    scene, _, _ = fork.panel(731)
    scene = scene.select([0,1])
    model = fork.world.sites.body.RecallGraph(731)
    st = model.start(2)
    place = torch.tensor([0,1]); door = torch.tensor([1,0])
    x0,r0 = fork.world.route_tape(st,scene,place,door,3,7,False)
    x1,r1 = fork.world.route_tape(st,scene,place,door,3,7,True)
    for k in ("door","room","endpoint","paid"):
        torch.testing.assert_close(getattr(r0,k),getattr(r1,k),atol=0,rtol=0)
    assert torch.all(r0.displayed_endpoint!=r1.displayed_endpoint)
    diff = x0!=x1
    assert diff.nonzero()[:,0].unique().tolist()==[9,10]
    endpoints = fork.world.sites.world.ENDPOINT_PORTS
    assert diff.nonzero()[:,2].min() >= endpoints.start
    assert diff.nonzero()[:,2].max() < endpoints.stop


def test_source_interventions_are_independent_at_the_controller_and_value_inputs():
    model,head,_ = fork.frozen(731,"parent")
    scene, _, _ = fork.panel(731)
    scene = scene.select([0,1,2])
    state = model.start(3)
    site = torch.tensor([0,1,0]); door=torch.tensor([1,0,0])
    route,_=fork.world.route_tape(state,scene,site,door,3,7,False)
    z,m=head.start(3)
    without=route.clone()
    without[...,8:10]=0
    with torch.inference_mode():
        actual=fork.credited_run(head,z,m,route,"natural")
        blind_value=fork.credited_run(head,z,m,route,"value_blind")
        blind_trace=fork.credited_run(head,z,m,route,"trace_blind")
        phys_missing=fork.credited_run(head,z,m,without,"natural")
        torch.testing.assert_close(actual[0],blind_value[0],rtol=0,atol=0)
        torch.testing.assert_close(phys_missing[0],blind_trace[0],rtol=0,atol=0)
        assert not torch.equal(actual[1],blind_value[1])
        for mode in ("value_blind","trace_blind"):
            reduced=fork.credited_run(head,z,m,without,mode)
            torch.testing.assert_close(phys_missing[1], reduced[1], atol=0,rtol=0)


def test_four_way_signed_scores_have_known_extremes():
    for rows,want in (([1,1,0,0],(1,0,1,1)), ([1,0,1,0],(0,1,0,1)),
                      ([1,1,1,1],(0,0,.5,.5))):
        actual = fork.effects(np.array([rows],dtype=float))
        np.testing.assert_array_equal(np.array(actual).ravel(),want)
