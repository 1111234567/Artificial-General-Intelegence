"""Resume registered experience forks with a float32 gradient-additivity audit."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys
from unittest.mock import patch

import torch

from . import learning_fork_experience_fork as fork


PAIRS = (("prefix_scores", "terminal_scores"), ("prefix_payoff", "terminal_payoff"))
ROUNDOFF = 32 * torch.finfo(torch.float32).eps


def audit_gradients(head, logp, paid, kind, shuffled):
    params = [parameter for parameter in head.parameters() if parameter.requires_grad]
    gradients = {}
    for mode in fork.MODES[:-1]:
        loss = -(logp * fork.credit_advantage(paid, kind, mode, shuffled)).mean()
        tensors = torch.autograd.grad(loss, params, retain_graph=True)
        gradients[mode] = torch.cat([tensor.reshape(-1) for tensor in tensors]).double()
    full = gradients["full"]
    residuals = {}
    for first, second in PAIRS:
        left, right = gradients[first], gradients[second]
        residual = left + right - full
        bound = ROUNDOFF * (left.abs() + right.abs() + full.abs()).clamp_min(1.)
        ratio = (residual.abs() / bound).max().item()
        if not ratio <= 1.:
            raise ValueError(f"{kind} {first} + {second} additivity residual exceeds bound ({ratio:.4g})")
        residuals[first] = dict(max_abs=residual.abs().max().item(), max_bound_fraction=ratio,
                                residual_l2=residual.norm().item())
    results = {mode: dict(l2=value.norm().item(),
                          cosine_to_full=(torch.nn.functional.cosine_similarity(value, full, dim=0).item()
                                          if value.norm() > 0 else None))
               for mode, value in gradients.items()}
    results["additivity_audit"] = dict(source=fork.paths.DIGEST(__file__), roundoff=ROUNDOFF, pairs=residuals)
    return results


def run(case):
    with patch.object(fork, "gradient_metrics", audit_gradients):
        fork.simulate(case)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case")
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=2)
    args = parser.parse_args()
    cases = fork.register()
    if args.case:
        if args.case not in cases:
            parser.error(f"Unknown registered case {args.case}")
        run(args.case)
        return

    registration = fork.paths.DIGEST(fork.WINDOWS)
    source = fork.paths.DIGEST(fork.__file__)

    def launch(case):
        path = fork.DATA / f"{case}.json"
        if path.exists():
            previous = fork.paths.read_json(path)
            if previous["case"] != cases[case] or previous["window_registration"] != registration:
                raise ValueError(f"Registered window differs for {case}")
            if previous["source"] != source:
                raise ValueError(f"Registered fork source differs for {case}")
            amendment = previous["first_gradient_metrics"].get("additivity_audit")
            if amendment and amendment["source"] != fork.paths.DIGEST(__file__):
                raise ValueError(f"Audit source differs for {case}")
            return
        with (fork.DATA / f"{case}.audit-amendment.log").open("w", encoding="utf8") as log:
            subprocess.run([sys.executable, "-m", __spec__.name, "--case", case],
                           stdout=log, stderr=subprocess.STDOUT, check=True)

    with ThreadPoolExecutor(args.jobs) as workers:
        list(workers.map(launch, cases))


if __name__ == "__main__":
    main()
