"""Run the same independent mixed curriculum from the earlier return-only sensory fit."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import subprocess
import sys

import numpy as np
import torch

from . import receipt_order_fit as fit
from . import receipt_order_fit_audit as fit_audit
from . import receipt_order_world as world
from . import interleave_revisit_train as store


KIND = "independent_mixed"
PARENT = "sense"
DIR = fit.DATA / "unguided"
PLAN = fit.EVIDENCE / "unguided-plan.md"


def path(birth):
    return DIR / f"{KIND}-{birth}.pt"


def protocol(birth):
    return dict(course=fit.protocol(birth, KIND), extension=fit.digest(PLAN), code=fit.digest(__file__),
                prior=fit.digest(fit.parent.path(birth, PARENT)))


def start(birth):
    model, head, _ = fit.parent.load(birth, PARENT)
    assert not head.body_inputs
    head.train().requires_grad_(True)
    head.inherited.eval().requires_grad_(False)
    return model.eval().requires_grad_(False), head


def load_final(birth):
    model, head = start(birth)
    ck = torch.load(path(birth), map_location="cpu", weights_only=True)
    if ck["protocol"] != protocol(birth) or ck["step"] != fit.STEPS:
        raise ValueError(f"Incompatible or unfinished return-only-parent continuation: {birth}")
    if ck["frozen_body"] != fit.state_digest(model.state_dict()):
        raise ValueError(f"Frozen body differs: {birth}")
    for name, value in head.inherited.state_dict().items():
        torch.testing.assert_close(value, ck["head"]["inherited." + name], atol=0, rtol=0)
    head.load_state_dict(ck["head"], strict=True)
    return model, head.eval().requires_grad_(False), fit.digest(path(birth))


def train(birth):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model, head = start(birth)
    spec = protocol(birth)
    body_sha = fit.state_digest(model.state_dict())
    opt = fit.new_optimizer(head)
    last, log, ledger = 0, [], []
    destination = path(birth)
    if destination.exists():
        ck = torch.load(destination, map_location="cpu", weights_only=True)
        if ck["protocol"] != spec or ck["frozen_body"] != body_sha:
            raise ValueError(f"Incompatible continuation checkpoint: {destination}")
        head.load_state_dict(ck["head"], strict=True)
        opt.load_state_dict(ck["opt"])
        last, log, ledger = ck["step"], ck["log"], ck["ledger"]
    for step in range(last + 1, fit.STEPS + 1):
        scene, order, draws, inversions = world.episodes(birth, step, fit.BATCH)
        e, r = world.starts(birth, step, KIND)
        metrics, routes = fit.update(model, head, opt, scene, order, draws, e, r, inversions)
        log.append(metrics)
        ledger.append(routes)
        if step % fit.INTERVAL == 0:
            assert fit.state_digest(model.state_dict()) == body_sha
            world.sites.previous.atomic(destination, lambda tmp: torch.save(dict(
                step=step, protocol=spec, frozen_body=body_sha, head=head.state_dict(), opt=opt.state_dict(),
                log=log, ledger=ledger), tmp))
            print(birth, step, np.mean(log[-fit.INTERVAL:], axis=0).round(4).tolist(), flush=True)


def register():
    registered = {str(birth): protocol(birth) for birth in fit.BIRTHS}
    manifest = fit.EVIDENCE / "unguided-protocol.json"
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf8")) != json.loads(json.dumps(registered)):
            raise ValueError("Registered return-only-parent protocol differs")
    else:
        store._write_json(manifest, registered)


def audit():
    torch.set_num_threads(1)
    result = {}
    for birth in fit.BIRTHS:
        model, head, sha = load_final(birth)
        main_model, main_head, _ = fit.load_final(birth, KIND)
        assert fit.state_digest(model.state_dict()) == fit.state_digest(main_model.state_dict())
        assert fit.state_digest(head.inherited.state_dict()) == fit.state_digest(main_head.inherited.state_dict())
        run, _ = fit_audit.audit_case(birth, KIND, load_final, path(birth), start)
        baseline, _ = fit_audit.audit_case(birth, KIND)
        for key in ("paired_world_order_uniforms", "paired_inversion_draw", "timing_updates_by_visit"):
            assert run[key] == baseline[key]
        run["checkpoint"] = sha
        result[str(birth)] = run
    store._write_json(fit.EVIDENCE / "unguided-audit.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--birth", type=int, choices=fit.BIRTHS)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    DIR.mkdir(parents=True, exist_ok=True)
    register()
    if args.audit:
        audit()
    elif args.birth is not None:
        train(args.birth)
    else:
        def launch(birth):
            with (DIR / f"{birth}.log").open("a", encoding="utf8") as log:
                subprocess.run([sys.executable, "-m", __spec__.name, "--birth", str(birth)],
                               stdout=log, stderr=subprocess.STDOUT, check=True)

        with ThreadPoolExecutor(args.jobs) as pool:
            list(pool.map(launch, fit.BIRTHS))
        audit()


if __name__ == "__main__":
    main()
