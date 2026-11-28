from dataclasses import fields
from unittest.mock import patch

import torch
from torch.nn import functional as F

from experiments.pulse_game import delayed_binding_stream as stream


def test_composed_writes_match_tick_by_tick_values_and_gradients():
    rng = torch.Generator().manual_seed(44991)
    for ticks in (1, 2, 5, 48, 53):
        start = torch.randn(3,2,generator=rng,dtype=torch.float64,requires_grad=True)
        key = F.normalize(torch.randn(ticks,3,2,generator=rng,dtype=start.dtype),dim=-1).requires_grad_()
        gate = torch.rand(ticks,3,generator=rng,dtype=start.dtype,requires_grad=True)
        value = torch.randn(ticks,3,generator=rng,dtype=start.dtype,requires_grad=True)
        ref = start
        for k,g,v in zip(key,gate,value):
            ref = ref + g[:,None]*k*(v-(ref*k).sum(-1))[:,None]
        batched = stream.compose_writes(start,key,gate,value)
        torch.testing.assert_close(batched,ref,atol=1e-12,rtol=1e-12)
        inputs = (start,key,gate,value)
        actual = torch.autograd.grad(batched.sum(),inputs)
        expected = torch.autograd.grad(ref.sum(),inputs)
        for a,b in zip(actual,expected):
            torch.testing.assert_close(a,b,atol=1e-12,rtol=1e-12)


def test_no_extra_delay_replays_full_native_route_and_obeys_hidden_feedback():
    model=stream.sites.body.RecallGraph(731).eval().requires_grad_(False)
    scene,seq,tape,_=stream.episodes(731,43,4)
    with torch.no_grad():
        st=model.start(len(scene))
        ready,q,trial,x,h=stream.prepare(model,st,scene,seq[0],tape[0])
        ref=stream.sites.prepare(model,st,scene,seq[0])
        for f in fields(st):
            torch.testing.assert_close(getattr(ref,f.name),getattr(ready,f.name),atol=0,rtol=0)
        assert x.shape[:2] == h.shape[:2] == (15,4)
        action=stream.sites.world.select(model,trial.final,tape[0,:,1],0.).side
        for hide in (False,True):
            end,tape1,hs,outcome=stream.route(model,trial.final,scene,seq[0],action,0,hide)
            native,receipt=stream.sites.physical(trial.final,scene,seq[0],action,model,hide=hide)
            for f in fields(st):
                torch.testing.assert_close(getattr(end,f.name),getattr(native,f.name),atol=0,rtol=0)
            for f in fields(receipt):
                torch.testing.assert_close(getattr(outcome,f.name),getattr(receipt,f.name),atol=0,rtol=0)
            _,late,_,_=stream.route(model,trial.final,scene,seq[0],action,24,hide)
            torch.testing.assert_close(tape1[:6],late[:6],atol=0,rtol=0)
            assert not late[6:30].any()
            torch.testing.assert_close(tape1[-2:],late[-2:],atol=0,rtol=0)


def test_no_boundary_signal_in_trace_or_fast_weight():
    model,old,_=stream.old.load(731,"plastic")
    scene,seq,tape,_=stream.episodes(731,7,4)
    with torch.no_grad():
        _,_,_,x,h=stream.prepare(model,model.start(4),scene,seq[0],tape[0])
        for kind in ("sense","body"):
            head=stream.Stream(731,kind,old)
            z,m=head.start(4)
            final,mem,signals=head.run(z,m,x,h)
            split,middle,first=head.run(z,m,x[:6],h[:6])
            later,remaining,last=head.run(split,middle,x[6:],h[6:])
            torch.testing.assert_close(later,final)
            torch.testing.assert_close(remaining,mem)
            for a,b,want in zip(first,last,signals):
                torch.testing.assert_close(torch.cat((a,b)),want)


def test_teacher_key_is_not_used_for_deployed_choices_or_post_receipt_state():
    model,inherited,_=stream.old.load(731,"plastic")
    scene,seq,tape,_=stream.episodes(731,9,4)
    head=stream.Stream(731,"sense_guided",inherited)
    with torch.no_grad():
        st=model.start(len(scene))
        z,m=head.start(len(scene))
        args=(model,head,st,z,m,scene,seq[0],tape[0],12)
        actual=stream.visit(*args,integrate=True)
        with patch.object(inherited,"key",side_effect=lambda x:torch.zeros_like(x)):
            masked=stream.visit(*args,integrate=True)
        for f in fields(st):
            torch.testing.assert_close(getattr(actual[0],f.name),getattr(masked[0],f.name),atol=0,rtol=0)
        for i in (1,2,4,5):
            torch.testing.assert_close(actual[i],masked[i],atol=0,rtol=0)
        assert actual[6] is None and masked[6] is None
