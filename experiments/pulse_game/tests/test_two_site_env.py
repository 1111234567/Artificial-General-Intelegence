import numpy as np
import pytest
import torch

from experiments.pulse_game import receipt_order_eval as original
from experiments.pulse_game.two_site_env import TwoSiteEnv


def batch():
    return dict(case_id=np.array([23]), goal=np.array([3]), site_flip=np.array([1]), room_flip=np.array([1]),
                site=np.array([[0,1,0]]), best=np.array([[[1,0],[1,0],[0,0]]]),
                visual_best=np.array([[[0,1],[1,0],[1,0]]]), starts=np.array([[[0,12],[6,6],[12,0]]]),
                draws=np.array([[[.2,.8],[.5,.3],[.9,.1]]]), window=16)


def test_numpy_stream_agrees_with_native_route_for_both_doors_and_all_event_orders():
    data=batch()
    template=original.SITES.body.RecallGraph(731).start(1)
    for door in (0,1):
        env=TwoSiteEnv(data)
        prompt=env.reset()
        for i, site in enumerate(data["site"][0]):
            game=original.SITES.make_game([[3,*data["best"][0,i],1,1]])
            assert prompt.shape==(15,10)
            assert np.all(prompt[:2,2 + (int(site)^1)]==1) and not prompt[5:].any()
            np.testing.assert_array_equal(prompt[2:5,4:7],np.repeat(game.goals.numpy(),3,axis=0))
            source=original.route_inputs(template,game,torch.tensor([site]),torch.tensor([door]),
                torch.tensor(data["visual_best"][0,i:i+1]),data["starts"][0,i:i+1],16)
            transition=env.step(door)
            np.testing.assert_array_equal(transition.feedback,source[0][:,0].numpy())
            assert transition.reward==source[3].item()
            prompt=transition.next_prompt
        assert prompt is None
        with pytest.raises(RuntimeError):
            env.step(0)


def test_invalid_actions_do_not_consume_the_visit_and_uniforms_are_reproducible():
    env=TwoSiteEnv(batch())
    with pytest.raises(RuntimeError):
        env.step(0)
    prompt=env.reset()
    with pytest.raises(ValueError):
        env.step(2)
    with pytest.raises(ValueError):
        env.step_probability(float("nan"))
    assert env.sample_query(.21)==1 and env.sample_query(.19)==0
    assert env.step_probability(.76).reward==-1
    np.testing.assert_array_equal(env.reset(),prompt)
    assert env.step_probability(.81).reward==1
