"""Audit every realized route, previous-receipt label, paired tape, and final state."""

from itertools import product
import json

import torch
from torch.nn import functional as F

from . import motor_binding_native as fit


RESULT = fit.EVIDENCE / "native-fit-audit.json"


def audit_update(birth, step, saved):
    scene, rows, order, draws = fit.sample(birth, step)
    i = step - 1
    torch.testing.assert_close(saved["worlds"][i], rows)
    torch.testing.assert_close(saved["draws"][i], draws, rtol=0, atol=0)
    site, query, door, room, endpoint, paid, target = saved["routes"][i].long().unbind(2)
    torch.testing.assert_close(site, order)
    torch.testing.assert_close(site.sum(0), torch.full((fit.BATCH,), 3))
    sampled, _, likelihood = fit.fork_lesson_whatif.pick(saved["logits"][i], draws, fit.EXPLORATION)
    torch.testing.assert_close(torch.stack((query, door), dim=2), sampled)
    torch.testing.assert_close(room, door ^ scene.room_flip)
    good_door = scene.best.T.gather(0, site)
    torch.testing.assert_close(endpoint, torch.where(door == good_door, scene.goals.argmax(1), scene.goals.argmin(1)))
    torch.testing.assert_close(paid.float(), scene.goals.T.gather(0, endpoint))
    torch.testing.assert_close(paid, 2 * (door == good_door).long() - 1)

    prior = torch.full_like(scene.best, -1)
    life = torch.arange(fit.BATCH)
    credit = []
    for t in range(fit.VISITS):
        torch.testing.assert_close(prior[life, site[t]], target[t])
        prior[life, site[t]] = torch.where(paid[t] > 0, door[t], 1 - door[t])
        valid = target[t] >= 0
        credit.append(F.binary_cross_entropy_with_logits(
            saved["logits"][i, t, valid, 1], target[t, valid].float(), reduction="sum",
        ))
    labels = (target >= 0).sum(0)
    torch.testing.assert_close(labels, torch.full_like(labels, fit.VISITS - 2))
    returns = paid.float().flip((0,)).cumsum(0).flip((0,))
    others = (returns.sum(1, keepdim=True) - returns) / (fit.BATCH - 1)
    policy = -(likelihood.sum(2) * (returns - others)).mean()
    teacher = torch.stack(credit).sum() / int(labels.sum())
    recomputed = torch.stack((paid.float().mean(), policy, teacher))
    torch.testing.assert_close(saved["curve"][i, :3], recomputed, rtol=1e-5, atol=1e-7)
    return int(labels.sum())


def replay_first_update(birth, kind, ledger):
    model, allow, _ = fit.initialize(birth, kind)
    optimizer = fit.sites.previous.new_optimizer(model)
    scene, _, order, draws = fit.sample(birth, 1)
    curve, route, logits = fit.update(model, optimizer, scene, order, draws, allow if kind == "motor" else None)
    for observed, key in ((curve, "curve"), (route, "routes"), (logits, "logits")):
        torch.testing.assert_close(observed, ledger[key][0], rtol=0, atol=0)


def changes(before, after):
    if before.dtype == torch.float32:
        return before.contiguous().view(torch.int32) != after.contiguous().view(torch.int32)
    return before != after


@torch.inference_mode()
def matched_collateral(parent, continued):
    """Compare each frozen body on the same no-feedback preparation and fixed trial side."""
    conditions = list(product(range(len(fit.sites.world.GOAL_ORDERS)), (0, 1), (0, 1)))
    scene = fit.sites.make_game([[goal, 0, 0, 0, 0] for goal, _, _ in conditions])
    site = torch.tensor([place for _, place, _ in conditions])
    fixed_query = torch.tensor([query for _, _, query in conditions])
    outputs = []
    for model in (parent, continued):
        state = fit.sites.prepare(model, model.start(len(scene)), scene, site)
        trial = fit.sites.body.try_side(model, state, fixed_query)
        outputs.append({
            "query_probability_before_trial": model.logit(state).sigmoid(),
            "shadow_activity_at_first_trial_tick": trial.states[0].h[:, fit.REGION:],
            "shadow_activity_at_final_trial_tick": trial.final.h[:, fit.REGION:],
            "primary_recall_current_at_read_tick": trial.read.current,
            "primary_fast_at_final_trial_tick": trial.final.fast[:, :fit.REGION, :fit.REGION],
            "primary_candidate_at_final_trial_tick": trial.final.candidate,
            "action_probability_after_fixed_trial": model.logit(trial.final).sigmoid(),
        })
    differences = {}
    for name, before in outputs[0].items():
        delta = (outputs[1][name] - before).abs()
        differences[name] = {"max_abs": float(delta.max()), "mean_abs": float(delta.mean())}
    return differences


def audit_fit(birth, kind, saved, registration):
    model, meta, sha = fit.load_final(birth, kind)
    parent, _, parent_sha = fit.credit.load(birth)
    start, end = parent.state_dict(), model.state_dict()
    assert type(parent) is type(model) and parent.source == model.source == "live"
    assert start.keys() == end.keys()
    allow = fit.allow_motor(parent)
    assert saved["step"] == fit.STEPS
    assert saved["signature"] == meta["signature"] == fit.signature(birth, kind, parent_sha)
    assert saved["initial_sha256"] == meta["initial_sha256"] == fit.state_digest(start)
    assert saved["state_sha256"] == meta["state_sha256"] == fit.state_digest(saved["state"]) == fit.state_digest(end)
    assert fit.digest(fit.ledger_path(birth, kind)) == meta["ledger_sha256"]
    assert saved["curve"].shape == (fit.STEPS, len(fit.CURVE_COLUMNS))
    assert saved["worlds"].shape == (fit.STEPS, fit.BATCH, len(fit.WORLD_COLUMNS))
    assert saved["routes"].shape == (fit.STEPS, fit.VISITS, fit.BATCH, len(fit.ROUTE_COLUMNS))
    assert saved["draws"].shape == saved["logits"].shape == (fit.STEPS, fit.VISITS, fit.BATCH, len(fit.LOGIT_COLUMNS))
    assert torch.isfinite(saved["curve"]).all() and torch.isfinite(saved["logits"]).all()
    changed = {}
    for name in end:
        assert end[name].shape == start[name].shape and end[name].dtype == start[name].dtype
        changed[name] = changes(start[name], end[name])
    assert not any(changed[name].any() for name, _ in model.named_buffers())
    assert not (changed["weight"] & ~model.mask[:fit.REGION]).any()

    assert [row["step"] for row in saved["checks"]] == list(range(fit.SAVE_EVERY, fit.STEPS + 1, fit.SAVE_EVERY))
    assert saved["checks"][-1]["state_sha256"] == meta["state_sha256"]
    assert len({row["state_sha256"] for row in saved["checks"]}) == len(saved["checks"])
    assert saved["checks"][-1]["optimizer_sha256"] == saved["optimizer_sha256"]
    initial_fixed, final_fixed = fit.fixed_digest(start, allow), fit.fixed_digest(end, allow)
    assert saved["checks"][-1]["outside_motor_sha256"] == final_fixed
    assert initial_fixed == registration["parents"][str(birth)]["motor"]["frozen_initial_sha256"]
    trainable = fit.initialize(birth, kind)[0]
    optimizer = fit.sites.previous.new_optimizer(trainable)
    fresh_group = {key: value for key, value in optimizer.param_groups[0].items() if key != "params"}
    recorded_group = {key: value for key, value in saved["optimizer"]["param_groups"][0].items() if key != "params"}
    assert fresh_group == recorded_group
    optimizer.load_state_dict(saved["optimizer"])
    assert fit.sites.previous.optimizer_digest(optimizer) == saved["optimizer_sha256"]
    assert all(values["step"].item() == fit.STEPS for values in optimizer.state.values())
    outside_changed = 0
    for name, different in changed.items():
        outside_changed += int((different & ~allow[name]).sum() if name in allow else different.sum())
    if kind == "motor":
        assert outside_changed == 0
        assert {row["outside_motor_sha256"] for row in saved["checks"]} == {initial_fixed}
        fit.verify_optimizer_mask(trainable, optimizer, allow)
    else:
        assert outside_changed > 0
        assert len(optimizer.state) == len(list(trainable.parameters()))

    replay_first_update(birth, kind, saved)
    labels = sum(audit_update(birth, step, saved) for step in range(1, fit.STEPS + 1))
    assert labels == fit.STEPS * fit.BATCH * (fit.VISITS - 2)
    return dict(checkpoint_sha256=sha, parent_sha256=parent_sha, state_sha256=meta["state_sha256"],
                ledger_sha256=meta["ledger_sha256"], optimizer_sha256=saved["optimizer_sha256"],
                changed_scalars={name: int(value.sum()) for name, value in changed.items()},
                changed_outside_motor=outside_changed, outside_motor_initial_sha256=initial_fixed,
                outside_motor_final_sha256=final_fixed, registered_motor_mask_sha256=fit.state_digest(allow),
                checked_intervals=saved["checks"], exact_replay_first_update=True, verified_prior_receipt_labels=labels,
                physically_realized_visits=fit.STEPS * fit.BATCH * fit.VISITS,
                matched_no_feedback_collateral_vs_parent=matched_collateral(parent, model),
                first64=saved["curve"][:64].mean(0).tolist(), final64=saved["curve"][-64:].mean(0).tolist(),
                training_seconds=saved["seconds"])


def audit_all():
    fit.sites.previous.base.prior_fit.configure("cpu")
    protocol_sha = fit.register()
    registration = json.loads(fit.REGISTRATION.read_text(encoding="utf8"))
    results, paired = {}, {}
    for birth in fit.BIRTHS:
        ledgers = {kind: torch.load(fit.ledger_path(birth, kind), weights_only=True, map_location="cpu")
                   for kind in fit.KINDS}
        motor, whole = (ledgers[kind] for kind in fit.KINDS)
        for inputs in (motor["worlds"], motor["draws"], motor["routes"][..., 0]):
            assert inputs.size(0) == fit.STEPS
        torch.testing.assert_close(motor["worlds"], whole["worlds"])
        torch.testing.assert_close(motor["draws"], whole["draws"], rtol=0, atol=0)
        torch.testing.assert_close(motor["routes"][..., 0], whole["routes"][..., 0])
        assert motor["initial_sha256"] == whole["initial_sha256"]
        for columns in ("routes", "logits"):
            torch.testing.assert_close(motor[columns][0], whole[columns][0], rtol=0, atol=0)
        paired[str(birth)] = {
            "tape_sha256": fit.state_digest({name: value for name, value in (
                ("worlds", motor["worlds"]), ("draws", motor["draws"]), ("site", motor["routes"][..., 0]),
            )}),
            "same_initial_state": True,
            "same_first_update_routes_and_logits": True,
        }
        for kind, ledger in ledgers.items():
            results[f"{kind}-{birth}"] = audit_fit(birth, kind, ledger, registration)
            print("verified", kind, birth, results[f"{kind}-{birth}"]["checkpoint_sha256"], flush=True)
    result = dict(registration_sha256=protocol_sha, audit_source_sha256=fit.digest(__file__), fits=results,
                  paired_tapes=paired, training_curve_columns=fit.CURVE_COLUMNS,
                  collateral_design="Six goal orders × two site markers × two fixed trial sides, blank initial state, no feedback")
    fit.atomic(RESULT, lambda file: file.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8"))


if __name__ == "__main__":
    audit_all()
