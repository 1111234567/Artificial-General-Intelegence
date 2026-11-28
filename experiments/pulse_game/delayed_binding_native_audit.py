"""Rebuild paired schedules, real routes, losses, and frozen native-fit provenance."""

from dataclasses import fields
import json

import torch
from torch.nn import functional as F

from . import delayed_binding_native as fit


RESULT = fit.EVIDENCE / "native-fit-audit.json"


def assert_bits(left, right):
    torch.testing.assert_close(left, right, rtol=0, atol=0)
    if left.dtype == torch.float32:
        assert torch.equal(left.contiguous().view(torch.int32), right.contiguous().view(torch.int32))


@torch.inference_mode()
def audit_zero_anchor(model, birth):
    scene, _, order, draws = fit.sample(birth, 1)
    for hide in (False, True):
        reference, current = (model.start(len(scene)) for _ in range(2))
        for site, pair in zip(order, draws, strict=True):
            expected = fit.sites.visit(model, reference, scene, site, pair, fit.EXPLORATION, hide=hide)
            observed = fit.visit(model, current, scene, site, pair, fit.EXPLORATION, extra=0, hide=hide)
            for x, y in zip(expected, observed, strict=True):
                assert type(x) is type(y)
                for field in fields(x):
                    assert_bits(getattr(x, field.name), getattr(y, field.name))
            reference, current = expected[0], observed[0]
    return 2 * fit.VISITS * len(scene)


def audit_update(birth, kind, step, saved):
    scene, rows, order, draws = fit.sample(birth, step)
    i = step - 1
    assert_bits(saved["worlds"][i], rows)
    assert_bits(saved["draws"][i], draws)
    assert_bits(saved["delays"][i], torch.tensor(fit.schedule(birth, step, kind), dtype=torch.int8))
    site, query, door, room, endpoint, paid, target = saved["routes"][i].long().unbind(2)
    assert_bits(site, order)
    assert_bits(site.sum(0), torch.full((fit.BATCH,), 3))
    sampled, _, likelihood = fit.fork_lesson_whatif.pick(saved["logits"][i], draws, fit.EXPLORATION)
    assert_bits(torch.stack((query, door), dim=2), sampled)
    assert_bits(room, door ^ scene.room_flip)
    best = scene.best.T.gather(0, site)
    assert_bits(endpoint, torch.where(door == best, scene.goals.argmax(1), scene.goals.argmin(1)))
    assert_bits(paid.float(), scene.goals.T.gather(0, endpoint))
    assert_bits(paid, 2 * (door == best).long() - 1)
    prior = torch.full_like(scene.best, -1)
    life = torch.arange(fit.BATCH)
    bce = []
    for t in range(fit.VISITS):
        assert_bits(prior[life, site[t]], target[t])
        prior[life, site[t]] = torch.where(paid[t] > 0, door[t], 1 - door[t])
        valid = target[t] >= 0
        bce.append(F.binary_cross_entropy_with_logits(
            saved["logits"][i, t, valid, 1], target[t, valid].float(), reduction="sum",
        ))
    labels = (target >= 0).sum(0)
    assert_bits(labels, torch.full_like(labels, fit.VISITS - 2))
    returns = paid.float().flip((0,)).cumsum(0).flip((0,))
    baseline = (returns.sum(1, keepdim=True) - returns) / (fit.BATCH - 1)
    policy = -(likelihood.sum(2) * (returns - baseline)).mean()
    teacher = torch.stack(bce).sum() / int(labels.sum())
    recomputed = torch.stack((paid.float().mean(), policy, teacher))
    torch.testing.assert_close(saved["curve"][i, :3], recomputed, rtol=1e-5, atol=1e-7)
    return int(labels.sum())


def read_ledger(birth, kind):
    return torch.load(fit.ledger_path(birth, kind), weights_only=True, map_location="cpu")


def audit_pair(variable, fixed):
    assert variable["step"] == fixed["step"] == fit.STEPS
    assert variable["delays"].shape == fixed["delays"].shape == (fit.STEPS, fit.VISITS)
    for name in ("worlds", "draws"):
        assert_bits(variable[name], fixed[name])
    assert_bits(variable["routes"][..., 0], fixed["routes"][..., 0])
    assert variable["initial_sha256"] == fixed["initial_sha256"]
    for name in ("routes", "logits"):
        assert_bits(variable[name][0, 0], fixed[name][0, 0])
    var_blocks = variable["delays"].reshape(-1, len(fit.LEVELS), fit.VISITS).long()
    fix_blocks = fixed["delays"].reshape(var_blocks.shape).long()
    expected = torch.tensor(fit.LEVELS).view(1, -1, 1).expand_as(var_blocks)
    assert_bits(var_blocks.sort(1).values, expected)
    assert (fix_blocks == fit.FIXED).all()
    assert_bits(var_blocks.sum(1), fix_blocks.sum(1))
    ticks = fit.STEPS * fit.BATCH * fit.VISITS * fit.sites.ROUND_TICKS
    return dict(
        initial_state_sha256=variable["initial_sha256"],
        identical_tape_sha256=fit.state_digest(dict(worlds=variable["worlds"], draws=variable["draws"],
                                                   sites=variable["routes"][..., 0])),
        per_arm_visits=fit.STEPS * fit.BATCH * fit.VISITS,
        first_visit_before_first_delay_matches_bitwise=True,
        equal_extra_ticks_by_rank_in_each_four_updates=True,
        per_arm_extra_ticks=int(var_blocks.sum()) * fit.BATCH,
        per_arm_total_ticks=ticks + int(var_blocks.sum()) * fit.BATCH,
    )


def audit_fit(birth, kind, saved):
    model, meta, sha = fit.load_final(birth, kind)
    parent, _, parent_sha = fit.credit.load(birth)
    assert type(parent) is type(model) and parent.source == model.source == "live"
    assert not model.training and all(not p.requires_grad for p in model.parameters())
    start, end = parent.state_dict(), model.state_dict()
    assert start.keys() == end.keys()
    assert saved["step"] == meta["step"] == fit.STEPS
    assert saved["signature"] == meta["signature"] == fit.signature(birth, kind, parent_sha)
    assert saved["initial_sha256"] == meta["initial_sha256"] == fit.state_digest(start)
    assert saved["state_sha256"] == meta["state_sha256"] == fit.state_digest(saved["state"]) == fit.state_digest(end)
    assert fit.digest(fit.ledger_path(birth, kind)) == meta["ledger_sha256"]
    for name, _ in model.named_buffers():
        assert_bits(start[name], end[name])
    changed = {name: int((p != start[name]).sum()) for name, p in model.named_parameters()}
    assert all(changed[name] > 0 for name in ("weight", "return_weight", *fit.PLASTIC_PARAMETERS))
    assert_bits(start["weight"][~model.mask[:fit.sites.world.REGION]],
                end["weight"][~model.mask[:fit.sites.world.REGION]])
    assert [row["step"] for row in saved["checks"]] == list(range(fit.SAVE_EVERY, fit.STEPS + 1, fit.SAVE_EVERY))
    assert saved["checks"][-1]["state_sha256"] == meta["state_sha256"]
    assert saved["checks"][-1]["optimizer_sha256"] == saved["optimizer_sha256"]
    assert all(torch.isfinite(saved[key]).all() for key in ("curve", "gradients", "logits"))
    trainable, _ = fit.initialize(birth)
    optimizer = fit.sites.previous.new_optimizer(trainable)
    fresh = [{key: v for key, v in group.items() if key != "params"} for group in optimizer.param_groups]
    recorded = [{key: v for key, v in group.items() if key != "params"} for group in saved["optimizer"]["param_groups"]]
    assert fresh == recorded
    optimizer.load_state_dict(saved["optimizer"])
    assert fit.sites.previous.optimizer_digest(optimizer) == saved["optimizer_sha256"]
    assert set(optimizer.state) == set(trainable.parameters())
    assert all(values["step"].item() == fit.STEPS for values in optimizer.state.values())

    replay_opt = fit.sites.previous.new_optimizer(trainable)
    scene, _, order, draws = fit.sample(birth, 1)
    replay = fit.update(trainable, replay_opt, scene, order, draws, fit.schedule(birth, 1, kind))
    for key, value in replay.items():
        assert_bits(saved[key][0], value)
    labels = sum(audit_update(birth, kind, step, saved) for step in range(1, fit.STEPS + 1))
    assert labels == fit.STEPS * fit.BATCH * (fit.VISITS - 2)
    gradient_audit = {}
    for (name, _), series in zip(model.named_parameters(), saved["gradients"].T, strict=True):
        gradient_audit[name] = dict(nonzero_updates=int((series > 0).sum()), first=float(series[0]),
                                    final64_median=float(series[-64:].median()))
    assert all(gradient_audit[name]["nonzero_updates"] > 0 for name in ("weight", *fit.PLASTIC_PARAMETERS))
    return dict(checkpoint_sha256=sha, parent_sha256=parent_sha, state_sha256=meta["state_sha256"],
                ledger_sha256=meta["ledger_sha256"], optimizer_sha256=saved["optimizer_sha256"],
                changed_scalars=changed, gradient_l2_preclip=gradient_audit, intervals=saved["checks"],
                exact_replay_first_update=True, verified_prior_receipt_labels=labels,
                zero_delay_bitwise_matched_visits=audit_zero_anchor(model, birth),
                first64=saved["curve"][:64].mean(0).tolist(), final64=saved["curve"][-64:].mean(0).tolist(),
                training_seconds=saved["seconds"])


def audit_all():
    fit.sites.previous.base.prior_fit.configure("cpu")
    protocol_sha = fit.register()
    results, pairs = {}, {}
    for birth in fit.BIRTHS:
        ledgers = {kind: read_ledger(birth, kind) for kind in fit.KINDS}
        pairs[str(birth)] = audit_pair(**ledgers)
        parent, _, _ = fit.credit.load(birth)
        pairs[str(birth)]["parent_zero_delay_bitwise_matched_visits"] = audit_zero_anchor(parent, birth)
        for kind, saved in ledgers.items():
            results[f"{kind}-{birth}"] = audit_fit(birth, kind, saved)
            print("verified", kind, birth, results[f"{kind}-{birth}"]["checkpoint_sha256"], flush=True)
    summary = dict(registration_sha256=protocol_sha, audit_source_sha256=fit.digest(__file__),
                   paired=pairs, fits=results, curve_columns=fit.CURVE_COLUMNS)
    fit.atomic(RESULT, lambda file: file.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                                   encoding="utf8"))


if __name__ == "__main__":
    audit_all()
