"""Audit and compare the fixed-address body with the paired adaptive-address body."""

from argparse import ArgumentParser
from dataclasses import fields
from io import BytesIO
from unittest.mock import patch

import numpy as np
import torch

from . import demand_recall_constant as constant
from . import demand_recall_eval as evaluation
from . import demand_recall_eval_report as report
from . import demand_recall_fit as fit
from . import demand_recall_fit_audit as audit


require, exact = audit.require, audit.exact


def training_checks(birth, final, metadata):
    target = constant.target(birth, checkpoint=True)
    require(metadata["ledger_sha256"] == fit.digest(target), "Fixed-address ledger fingerprint differs")
    checkpoint = torch.load(target, weights_only=True, map_location="cpu")
    require(checkpoint["signature"] == metadata["signature"] and checkpoint["step"] == fit.STEPS,
            "Invalid fixed-address checkpoint")
    require(fit.state_digest(checkpoint["state"]) == checkpoint["state_sha256"] == metadata["state_sha256"],
            "Fixed-address checkpoint and final differ")
    active_path = fit.ledger_path(birth, "active")
    active = torch.load(active_path, weights_only=True, map_location="cpu")
    exact(active["worlds"], checkpoint["worlds"], "Fixed-address cohort did not see the same worlds")
    exact(active["trace"][0, :, :len(fit.parent_fit.LEDGER_TRACE)],
          checkpoint["trace"][0, :, :len(fit.parent_fit.LEDGER_TRACE)], "First-life natural behavior differs")
    model = constant.initial_model(birth)
    initial = model.state_dict()
    require(fit.state_digest(initial) == metadata["initial_sha256"] == active["initial_sha256"],
            "Paired initial model state differs")
    del active

    _, counts = audit.audit_routes(constant.CONDITION, checkpoint, audit.independent_tables(birth))
    optimizer = fit.new_optimizer(model)
    optimizer.load_state_dict(checkpoint["optimizer"])
    require(checkpoint["optimizer_sha256"] == fit.optimizer_digest(optimizer), "Optimizer fingerprint differs")
    require(audit.parent_audit.prior_audit.state_count(checkpoint) == len(list(model.parameters())),
            "Fixed-address optimizer steps missing")
    delta = metadata["parameter_delta"]
    require(delta.keys() == dict(final.named_parameters()).keys(), "Missing parameter delta")
    for name, value in delta.items():
        exact(value, final.state_dict()[name] - initial[name], "Fixed-address parameter delta differs")
    for name, value in final.named_buffers():
        if name in initial:
            exact(value, initial[name], "Frozen birth anatomy changed")
    require(set(checkpoint["gradients"]) == {"1", str(fit.EASY_STEPS + 1)}, "Missing full-history witnesses")

    optimizer = fit.new_optimizer(model)
    curve, trace, gradient = fit.update(model, optimizer, *fit.episode(birth, 1), check_grad=True)
    exact(curve, checkpoint["curve"][0], "Fixed-address first losses differ")
    exact(trace, checkpoint["trace"][0], "Fixed-address first routes differ")
    require(gradient == checkpoint["gradients"]["1"], "Fixed-address first gradients differ")
    require(checkpoint["first_update"] == {"state_sha256": fit.state_digest(model.state_dict()),
                                           "optimizer_sha256": fit.optimizer_digest(optimizer)},
            "Fixed-address first parameter/optimizer update differed")
    serialized = BytesIO()
    torch.save({"state": model.state_dict(), "optimizer": optimizer.state_dict()}, serialized)
    serialized.seek(0)
    continuation = torch.load(serialized, weights_only=True, map_location="cpu")
    model = constant.initial_model(birth)
    optimizer = fit.new_optimizer(model)
    model.load_state_dict(continuation["state"], strict=True)
    optimizer.load_state_dict(continuation["optimizer"])
    curve, trace, _ = fit.update(model, optimizer, *fit.episode(birth, 2))
    exact(curve, checkpoint["curve"][1], "Fixed-address second losses differ after loading")
    exact(trace, checkpoint["trace"][1], "Fixed-address second routes differ after loading")
    gradients = {name: float(value.grad.norm()) for name, value in model.named_parameters()
                 if name in fit.recall.READER_STATE_KEYS}
    require(all(norm > 0. for norm in gradients.values()), "A fixed-address reader tensor lacked gradient")
    return {"initial_sha256": metadata["initial_sha256"], "ledger_sha256": metadata["ledger_sha256"],
            "parameter_delta_sha256": fit.state_digest(delta), "first_update_replayed_bitwise": True,
            "second_update_replayed_after_reload": True, "second_reader_gradient_norms": gradients,
            "address_parameter_delta_norm": float(delta["recall_address"].norm()),
            "last_256_training": dict(zip(fit.METRICS, checkpoint["curve"][-256:].mean(0).tolist(), strict=True)),
            **counts}


@torch.inference_mode()
def collect_fixed_address(model, panel):
    original = model.read
    expected = torch.nn.functional.linear(model.public_query, model.recall_address).tanh()
    n = fit.world.REGION
    seen, lower, upper = 0, 1., 0.

    def read_checked(state, **kwargs):
        nonlocal seen, lower, upper
        read = original(state, **kwargs)
        exact(read.address, read.address[:1].expand_as(read.address), "Address depended on the individual history")
        torch.testing.assert_close(read.address, expected.expand_as(read.address), rtol=3e-6, atol=2e-7)
        exact(read.matrix, state.fast[:, :n, :n], "Fixed address did not read the live native matrix")
        seen += len(state.h)
        lower, upper = min(lower, float(read.gate.min())), max(upper, float(read.gate.max()))
        return read

    with patch.object(model, "read", side_effect=read_checked):
        raw, physical = evaluation.collect(model, panel, "cpu", active=False)
    return raw, physical | {"fixed_address_rows_checked": seen, "gate_min": lower, "gate_max": upper,
                            "address_norm": float(expected.norm())}


def per_birth(birth, panel, tapes, sources):
    model, final, constant_sha = constant.load_final(birth)
    checks = training_checks(birth, model, final)
    raw, receipt = collect_fixed_address(model, panel)
    archive = fit.FIT_ROOT / f"constant-eval-{birth}.npz"
    fit.parent_fit.prior_fit.storage._write_raw(
        archive, **raw, **{field.name: getattr(panel.episode, field.name).numpy()
                          for field in fields(panel.episode)}, map_id=panel.map_id, group=panel.group,
        case=panel.case, donor=panel.donor, birth=birth, checkpoint=constant_sha, seeds=evaluation.SEEDS,
        draws=evaluation.DRAWS, source_names=list(sources), source_sha256=list(sources.values()))
    with np.load(archive, allow_pickle=False) as archived:
        fixed, _, _ = report.estimate(archived, "natural", panel, tapes)
    active_path = evaluation.raw_path("active", birth)
    with np.load(active_path, allow_pickle=False) as active_archive:
        require(str(active_archive["checkpoint"]) == fit.digest(fit.destination(birth, "active")),
                "Wrong active evaluation checkpoint")
        require(dict(zip(active_archive["source_names"], active_archive["source_sha256"], strict=True)) ==
                evaluation.fingerprint(fit.recall.__file__, fit.__file__), "Active evaluation sources differ")
        active, _, _ = report.estimate(active_archive, "natural", panel, tapes)
    return {"checkpoint_sha256": constant_sha, "archive_sha256": fit.digest(archive),
            "active_archive_sha256": fit.digest(active_path), "training": checks,
            "replay_verification": receipt, "fixed": fixed, "active": active}


def run(births):
    fit.parent_fit.prior_fit.configure("cpu")
    protocol = constant.register()
    panel = evaluation.panel()
    tapes = [evaluation.draws(seed, panel.group) for seed in evaluation.SEEDS]
    sources = evaluation.fingerprint(fit.recall.__file__, fit.__file__) | {
        "constant_protocol": protocol, "constant_eval": fit.digest(__file__),
        "constant_model": fit.digest(constant.__file__), "fit_audit": fit.digest(audit.__file__),
    }
    results = {}
    for birth in births:
        results[str(birth)] = per_birth(birth, panel, tapes, sources)
        print("fixed address", birth, "audited and evaluated", flush=True)

    indices = np.random.default_rng(report.BOOT_SEED).integers(len(births), size=(report.BOOT_REPS, len(births)))
    active = [dict(report.walk_metrics(result["active"])) for result in results.values()]
    fixed = [dict(report.walk_metrics(result["fixed"])) for result in results.values()]
    require(active[0].keys() == fixed[0].keys(), "The natural evaluation measures differ")
    summary = {}
    for path in active[0]:
        a, f = np.array([row[path] for row in active]), np.array([row[path] for row in fixed])
        summary["/".join(path)] = {"active": report.point_interval(a, indices),
                                   "fixed": report.point_interval(f, indices),
                                   "active_minus_fixed": report.point_interval(a - f, indices),
                                   "sign_by_birth": dict(zip(results, np.sign(a - f).tolist(), strict=True))}
    result = {"protocol_sha256": protocol, "sources": sources, "births": births, "worlds": len(panel.episode),
              "old_maps": np.unique(panel.map_id).tolist(), "active_minus_fixed_paired": summary,
              "birth_replays": results}
    if tuple(births) == fit.BIRTHS:
        fit.parent_fit.prior_fit.storage._write_json(fit.EVIDENCE / "constant-results.json", result)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--birth", type=int, choices=fit.BIRTHS, action="append")
    args = parser.parse_args()
    run(tuple(args.birth) if args.birth else fit.BIRTHS)


if __name__ == "__main__":
    main()
