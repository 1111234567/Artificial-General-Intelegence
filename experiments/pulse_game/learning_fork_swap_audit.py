"""Compare the swap forks to independent reconstructions and the published routes."""

from itertools import product

import numpy as np
import torch

from . import learning_fork_swap as swap


def audit(kind, tape, case, spec):
    saved_path = swap.DIR / case.name / "block.pt"
    independent_path = swap.DIR.parent / "future" / "starts" / f"{kind}-{tape}-{case.block_tape}.pt"
    saved = torch.load(saved_path, weights_only=True, map_location="cpu")
    independent = torch.load(independent_path, weights_only=True, map_location="cpu")
    key = independent["key"]
    expected = dict(kind=kind, prefix=tape, block=case.block_tape, lo=case.lo, hi=case.hi,
                    window=spec["selected"], prefix_sha=saved["key"]["from_checkpoint"])
    for name, value in expected.items():
        swap.paths.assert_exact(key[name], value, f"{case.name}/key/{name}")
    fields = ("step", "head", "opt", "ledger", "logs")
    for field in fields:
        swap.paths.assert_exact(saved[field], independent[field], f"{case.name}/{field}")
    return dict(swap_checkpoint=swap.digest(saved_path), independent_checkpoint=swap.digest(independent_path),
                exact_fields=list(fields), exact_updates=len(saved["ledger"]))


def routes(kind, tape, case):
    current = swap.DIR / case.name / f"terminal-{tape}-action.npz"
    previous = swap.evaluation.path(tape, kind)
    count = 0
    with np.load(current, allow_pickle=False) as recreated, np.load(previous, allow_pickle=False) as published:
        for name in ("design", "draws"):
            np.testing.assert_array_equal(recreated[name], published[name])
        for time, site in product(swap.evaluation.original.TIMES, (0, 1)):
            base = f"{time}/{site}"
            prefix = tuple((f"prefix/{i}", f"prefix/{base}/{i}") for i in range(1, 5))
            branch = tuple((name, f"reversal/{base}/1/0/{name}") for name in ("receipt", "current", "old"))
            for here, before in (*prefix, *branch):
                np.testing.assert_array_equal(recreated[f"{base}/{here}"], published[before])
                np.testing.assert_array_equal(recreated[f"{base}/sensors/{here}"], published[f"sensors/{before}"])
                count += len(recreated[f"{base}/{here}"])
    return dict(swap_routes=swap.digest(current), reference_routes=swap.digest(previous),
                exact_probability_and_physical_route_rows=count)


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    reconstructions, originals = {}, {}
    for kind in swap.paths.KINDS:
        spec, _ = swap.register(kind)
        for case in swap.cases(kind, spec["schedule"]):
            if case.window != "selected":
                continue
            reconstructions[case.name] = audit(kind, case.receiver, case, spec)
            if case.block_tape == case.receiver:
                originals[case.name] = routes(kind, case.receiver, case)
    swap.store._write_json(swap.EVIDENCE / "swap-cross-check.json", dict(
        code=swap.digest(__file__), independently_reconstructed=reconstructions, original_terminal_routes=originals))


if __name__ == "__main__":
    main()
