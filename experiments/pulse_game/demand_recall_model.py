"""Read the native primary fast weights once within the original internal trial."""

from dataclasses import dataclass, fields

import torch
from torch import nn
from torch.nn import functional as F

from . import double_visit_world as world
from . import reroute_world as reroute
from .fork_lesson_whatif import bridge_current


READ_TICK = world.MID_TICK + 1
SOURCES = ("live", "static", "none")
MODES = ("natural", "off", "self", "donor", "wrong_address", "current")
READER_STATE_KEYS = frozenset(("birth_matrix", "recall_address", "recall_gate", "recall_gate_bias", "recall_output"))


@dataclass(frozen=True)
class Read:
    matrix: torch.Tensor
    address: torch.Tensor
    gate: torch.Tensor
    response: torch.Tensor
    current: torch.Tensor


@dataclass(frozen=True)
class RecallTrial(world.Trial):
    read: Read


class RecallGraph(world.DoubleVisitGraph):
    """Use a primary-activity address and gate to add one local recurrent current."""

    def __init__(self, birth, source="live"):
        if source not in SOURCES:
            raise ValueError(f"Unknown reader source {source!r}")
        super().__init__(birth)
        self.source = source
        n = world.REGION
        birth_matrix = self.weight.detach()[:, :n] * self.mask[:n, :n]
        self.register_buffer("birth_matrix", birth_matrix.clone())
        self.recall_address = nn.Parameter(torch.eye(n))
        self.recall_gate = nn.Parameter(torch.zeros(1, n))
        self.recall_gate_bias = nn.Parameter(torch.zeros(1))
        self.recall_output = nn.Parameter(torch.zeros(n, n))

    def inherit(self, native):
        """Copy the entire native graph and retain this birth's original read control."""
        initial, inherited = self.state_dict(), native.state_dict()
        if initial.keys() - READER_STATE_KEYS != inherited.keys():
            raise ValueError("Inherited graph has different native parameters")
        self.load_state_dict(initial | inherited, strict=True)
        return self

    def read(self, state, *, mode="natural", donor_fast=None, address_override=None, current_override=None):
        if mode not in MODES:
            raise ValueError(f"Unknown reader mode {mode!r}")
        for selected, value in (("donor", donor_fast), ("wrong_address", address_override), ("current", current_override)):
            if (mode == selected) != (value is not None):
                raise ValueError(f"Mode {selected!r} and its replacement must be provided together")
        if mode == "donor" and self.source != "live":
            raise ValueError("A history donor can replace only the live fast read")

        n = world.REGION
        primary = state.h[:, :n]
        matrix = state.fast[:, :n, :n] if self.source == "live" else self.birth_matrix.expand(len(primary), -1, -1)
        if mode == "self":
            matrix = matrix.clone()
        if donor_fast is not None:
            matrix = _replacement(matrix, donor_fast, "Donor matrix")

        address = F.linear(primary, self.recall_address).tanh()
        if address_override is not None:
            address = _replacement(address, address_override, "Address")
        gate = F.linear(primary, self.recall_gate, self.recall_gate_bias).sigmoid()
        response = torch.bmm(matrix, address.unsqueeze(2)).squeeze(2)
        current = F.linear(response, self.recall_output) * gate
        if self.source == "none" or mode == "off":
            current = current * 0.
        if current_override is not None:
            current = _replacement(current, current_override, "Current")
        return Read(matrix, address, gate, response, current)


def _replacement(original, value, label):
    if value.shape != original.shape or value.dtype != original.dtype or value.device != original.device:
        raise ValueError(f"{label} replacement must match the receiver's shape, dtype, and device")
    return value


def try_side(model, prepared, query, *, mode="natural", donor_fast=None, address_override=None, current_override=None):
    """Keep the seven native ticks and add the read at the primary current sum on tick four."""
    n = world.REGION
    state = prepared
    silent = world.senses(state)
    pulse = model.probe_current(query)
    outbound = bridge_current(model.return_weight * model.mask[n:, :n], state.fast[:, n:, :n], state.h[:, :n])
    outbound = outbound + F.pad(pulse, (world.SHADOW_MOTOR.start, n - world.SHADOW_MOTOR.stop))

    states, returns = [], []
    for tick in range(1, world.TRIAL_TICKS + 1):
        outgoing = outbound if tick == 1 else None
        if tick == READ_TICK:
            read = model.read(state, mode=mode, donor_fast=donor_fast,
                              address_override=address_override, current_override=current_override)
            # Supply the original bridge current plus the local read at their shared summing site.
            # Save the actual bridge contribution separately in the native return record.
            back = bridge_current((model.weight * model.mask[:n])[:, n:], state.fast[:, :n, n:], state.h[:, n:])
            state, _ = model.tick(state, silent, feedback_override=back + read.current)
        else:
            state, back = model.tick(state, silent, outbound_override=outgoing)
        states.append(state)
        returns.append(back)

    native = reroute._trial(states, returns, pulse)
    return RecallTrial(*(getattr(native, field.name) for field in fields(native)), read)
