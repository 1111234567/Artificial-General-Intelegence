import numpy as np
import torch

from experiments.pulse_game import cross_write_geometry as geometry, cross_write_practice as fit


def test_reward_credit_distinguishes_joint_outcomes_and_independent_terminals():
    paid=torch.tensor([[1.,1.,1.,1.],[-1.,-1.,-1.,-1.],[1.,1.,1.,1.],[-1.,-1.,-1.,-1.],
                       [1.,1.,-1.,-1.],[1.,-1.,1.,-1.]])
    serial=fit.credit_returns(paid,"serial")
    separate=fit.credit_returns(paid,"separate")
    joint=fit.credit_returns(paid,"joint")
    for i in range(6):
        torch.testing.assert_close(serial[i],paid[i:].sum(0),atol=0,rtol=0)
    torch.testing.assert_close(separate[:4],serial[:4])
    torch.testing.assert_close(separate[4:],paid[4:])
    both=torch.tensor([3.,-1.,-1.,-1.])
    torch.testing.assert_close(joint[-2:],both.expand(2,-1))
    for i in range(4):
        torch.testing.assert_close(joint[i],paid[i:4].sum(0)+both)


def test_world_flip_is_local_and_terminal_queries_ask_each_place_once():
    pre,post,order,shown,tape,ep,taste=fit.episode(731,27)
    rows=torch.arange(fit.BATCH);current=order[3]
    torch.testing.assert_close(pre.best[rows,1-current],post.best[rows,1-current])
    assert (pre.best!=post.best).sum()==fit.BATCH//2
    torch.testing.assert_close(order[4]+order[5],torch.ones(fit.BATCH,dtype=torch.long))
    assert (order[:3].sum(0)>0).all() and (order[:3].sum(0)<3).all()


def test_halfplane_minima_and_natural_threshold():
    a=np.array([[1.,0.]]*4)
    b=np.array([[0.,1.],[0.,1.],[1.,0.],[-1.,0.]])
    edit,distance=geometry.closest(a,b,np.array([3.,-4.,2.,2.]),np.array([4.,-1.,1.,2.]))
    np.testing.assert_allclose(edit[:3],[[3,4],[0,0],[2,0]])
    np.testing.assert_allclose(distance[:3],[5,0,2])
    assert np.isinf(distance[3])
    logits=np.array([[3.,-2.],[.1,.1],[-4.,5.]])
    q=np.array([.2,.9,.1]);sign=np.array([1.,-1.,-1.])
    shift=geometry.threshold(logits,q,sign,.9)
    np.testing.assert_allclose(geometry.success(logits,q,sign,shift),.9,atol=1e-12)
