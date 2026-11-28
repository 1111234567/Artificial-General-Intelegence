"""A continuous recurrent eligibility trace with a learned write gate on every physical tick."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import motor_binding_port_fit as old


sites = old.port.sites
DATA = sites.ROOT / "data/delayed-binding-20261121"
EVIDENCE = sites.ROOT / "docs/evidence/delayed-binding-20261121"
PLAN = EVIDENCE / "stream-plan.md"
KINDS = ("sense", "sense_guided", "body", "body_guided")
LAGS = (0, 4, 12, 24)
WIDTH = 8


def delays(birth, step):
    block, slot = divmod(step-1, 4)
    rng = np.random.default_rng([94713413, birth, block])
    return np.array([rng.permutation(LAGS)[slot] for _ in range(6)])


def episodes(birth, step, batch):
    rng = np.random.default_rng([94713601, birth, step])
    scene = sites.make_game(rng.integers([6,2,2,2,2], size=(batch,5)))
    order = torch.from_numpy((rng.random((6,batch)).argsort(0) >= 3).astype(np.int64))
    tape = torch.from_numpy(rng.random((6,batch,2), dtype=np.float32))
    return scene, order, tape, delays(birth, step)


def drive(model, state, segments):
    xs, hs = [], []
    for pulse, ticks in segments:
        for _ in range(ticks):
            state, _ = model.tick(state, pulse)
            xs.append(pulse)
            hs.append(state.h)
    return state, torch.stack(xs), torch.stack(hs)


def prepare(model, state, scene, site, draws, *, forced_query=None):
    mark = sites.world.senses(state, room=site ^ scene.site_flip)
    zero = sites.world.senses(state)
    ready, x, h = drive(model, state, ((mark, sites.SITE_TICKS), (sites.world.senses(state, goal=scene.goals),
                       sites.world.GOAL_TICKS), (zero, sites.world.PREPARATION_TICKS)))
    query = sites.world.select(model, ready, draws[:,0], 0., forced=forced_query)
    trial = sites.body.try_side(model, ready, query.side)
    tape = torch.cat((x, zero.expand(sites.world.TRIAL_TICKS,-1,-1)))
    return ready, query, trial, tape, torch.cat((h, trial.activities))


def route(model, state, scene, site, chosen, lag, hidden):
    room = chosen ^ scene.room_flip
    preferred = scene.best.gather(1, site[:,None]).squeeze(1)
    end = torch.where(chosen == preferred, scene.goals.argmax(1), scene.goals.argmin(1))
    paid = scene.goals.gather(1,end[:,None]).squeeze(1)
    last = sites.world.senses(state, room=room) if hidden else sites.world.senses(state, room=room, endpoint=end, paid=paid)
    final, x, h = drive(model, state, ((sites.world.senses(state, door=chosen),1),
        (sites.world.senses(state, room=room),2), (sites.world.senses(state),3+int(lag)), (last,2)))
    return final, x, h, sites.world.Outcome(chosen,room,end,paid)


def compose_writes(memory, keys, gates, values):
    """Compose consecutive affine writes in temporal order, including odd-length tails."""
    # Each operator acts on homogeneous coordinates [m0, m1, 1].
    step = gates[...,None] * keys
    eye = torch.eye(2, dtype=memory.dtype, device=memory.device)
    A = eye - step[..., :, None] * keys[...,None,:]
    top = torch.cat((A, (step * values[...,None]).unsqueeze(-1)), -1)
    bottom = memory.new_tensor([0,0,1]).expand(*keys.shape[:2],1,3)
    ops = torch.cat((top,bottom), -2)
    while len(ops) > 1:
        even = len(ops) - len(ops)%2
        pairs = ops[1:even:2] @ ops[:even:2]
        ops = torch.cat((pairs,ops[even:])) if even != len(ops) else pairs
    return (ops[0,:,:2,:2] @ memory.unsqueeze(-1)).squeeze(-1) + ops[0,:,:2,2]


class Stream(nn.Module):
    def __init__(self, birth, kind, inherited):
        super().__init__()
        self.kind = kind
        self.inherited = inherited.eval().requires_grad_(False)
        self.body_inputs = kind.startswith("body")
        dim = 40 if self.body_inputs else 10
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(94713609+birth)
            self.trace = nn.GRU(dim, WIDTH)
            self.address = nn.Linear(WIDTH, 2)
            self.direction = nn.Linear(WIDTH,1)
            self.when = nn.Linear(WIDTH + dim,1)
            with torch.no_grad():
                self.trace.bias_ih_l0[WIDTH:2*WIDTH].copy_(torch.linspace(0.,3.4,WIDTH))
                self.when.bias.fill_(-4.)

    def start(self, count):
        ref = self.when.bias
        return ref.new_zeros(1,count,WIDTH), ref.new_zeros(count,2)

    def run(self, trace, memory, x, h, mode="natural"):
        inputs = h if self.body_inputs else x
        states, trace = self.trace(inputs,trace)
        key = F.normalize(self.address(states),dim=-1,eps=1e-5)
        action = self.direction(states).squeeze(-1).tanh()
        glogit = self.when(torch.cat((states,inputs),-1)).squeeze(-1)
        strength = self.inherited.rate.sigmoid() * glogit.sigmoid()
        taste = x[...,8] - x[...,9]
        event = torch.stack((action,taste),-1)
        value = torch.tanh(F.linear(event,self.inherited.value_in,self.inherited.value_bias)) @ self.inherited.value_out
        updated = memory if mode == "off" else compose_writes(memory,key,strength,value)
        return trace, updated, (key,action,glogit)


def visit(model, head, state, trace, memory, scene, site, tape, lag, *, exploration=0., mode="natural",
          integrate=False, teach=False):
    with torch.no_grad():
        ready, query, trial, x, h = prepare(model,state,scene,site,tape)
    z_choice, m_choice, (key, _, gate_before) = head.run(trace,memory,x,h,mode)
    logits = head.inherited.native_gain * model.logit(trial.final) + (key[-1]*m_choice).sum(1)
    door, probability, logp = old.port.pick(logits,tape[:,1],exploration)
    exact = None
    if integrate:
        other = sites.body.try_side(model,ready,1-query.side)
        if head.body_inputs:
            other_h = torch.cat((h[:-sites.world.TRIAL_TICKS],other.activities))
            _, alt_mem, (alt_key,_,_) = head.run(trace,memory,x,other_h,mode)
            alt_contribution = (alt_key[-1]*alt_mem).sum(1)
        else:
            alt_contribution = (key[-1]*m_choice).sum(1)
        alt = (head.inherited.native_gain*model.logit(other.final)+alt_contribution).sigmoid()
        weight = torch.where(query.side.bool(),query.probability,1-query.probability)
        exact = weight*probability + (1-weight)*alt
    with torch.no_grad():
        final, x_post, h_post, receipt = route(model,trial.final,scene,site,door,lag,mode=="hidden")
    if mode == "erase":
        retained, midmem, before = head.run(z_choice,m_choice,x_post[:-2],h_post[:-2])
        z, m, after = head.run(torch.zeros_like(retained),midmem,x_post[-2:],h_post[-2:])
        last_key, last_dir, post_gates = (torch.cat((a,b)) for a,b in zip(before,after))
    else:
        z, m, (last_key,last_dir,post_gates) = head.run(z_choice,m_choice,x_post,h_post,mode)
    target_key = head.inherited.key(x[0,:,sites.world.ROOM_PORTS])
    target_door = door.float()*2-1
    pre_gates = torch.cat((gate_before,post_gates[:-2]))
    auxiliary = None
    if teach:
        # Labels summarize only the actually seen cue, own door and physical taste timing.
        cue_loss = (1-(key[-1]*target_key).sum(-1)).mean()
        write_loss = (1-(last_key[-2:]*target_key).sum(-1)).mean()
        action_loss = (last_dir[-2:]-target_door).square().mean()
        gate_loss = .5*(F.softplus(pre_gates).mean()+F.softplus(-post_gates[-2:]).mean())
        auxiliary = .5*(cue_loss+write_loss)+action_loss+gate_loss
    with torch.no_grad():
        diagnostic = torch.column_stack(((key[-1]*target_key).sum(1),
            (last_key[-2:]*target_key).sum(-1).mean(0), (last_dir[-2:].sign()==target_door).float().mean(0),
            pre_gates.sigmoid().mean(0),post_gates[-2:].sigmoid().mean(0)))
    return final,z,m,receipt,logp,exact,auxiliary,diagnostic
