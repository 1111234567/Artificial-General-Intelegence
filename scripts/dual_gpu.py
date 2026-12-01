"""CLI entrypoint and compatibility re-exports for the local/dual-GPU scheduler."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.scheduler import (  # noqa: E402,F401
    DEFAULT_HOST,
    DEFAULT_KEY,
    DEFAULT_KNOWN_HOSTS,
    DEFAULT_PYTEST_TARGETS,
    DEFAULT_REMOTE_PYTHON,
    DEFAULT_REMOTE_ROOT,
    MSG_PREFIX,
    ProcessWorkerChannel,
    RemoteConfig,
    WorkerChannel,
    WorkerChannelError,
    _WorkerRuntime,
    _aggregate_dispatch_output,
    _build_dispatch_tasks,
    _collect_host_status,
    _collect_pytest_nodes,
    _fill_suite_defaults,
    _open_selected_workers,
    _remote_run_script,
    _remote_run_zip_unpack,
    cmd_dispatch,
    cmd_pytest,
    cmd_status,
    cmd_worker,
    collect_sync_whitelist,
    emit_framed_msg,
    load_checkpoint,
    open_local_worker,
    open_remote_worker,
    parse_framed_line,
    query_remote_hashes,
    run_work_stealing_pool,
    sha256_file,
    sync_to_remote,
)


def _add_remote_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--host", default=DEFAULT_HOST)
    p.add_argument("--key", default=DEFAULT_KEY)
    p.add_argument("--known-hosts", default=DEFAULT_KNOWN_HOSTS)
    p.add_argument("--remote-root", default=DEFAULT_REMOTE_ROOT)
    p.add_argument("--remote-python", default=DEFAULT_REMOTE_PYTHON)
    p.add_argument("--include-evidence", default="", help="Comma-separated docs/evidence/<name> dirs to include in sync")


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser with single-machine `--workers local` safe defaults."""
    p = argparse.ArgumentParser(description="Local/dual-GPU sync and dynamic LPT work-stealing orchestrator")
    sub = p.add_subparsers(dest="cmd", required=True)

    ps = sub.add_parser("sync", help="Incremental single-stream ZIP sync + SHA-256 verification to remote")
    _add_remote_flags(ps)

    pst = sub.add_parser("status", help="Inspect GPUs, NVRTC disk cache, and sync diff")
    _add_remote_flags(pst)

    pw = sub.add_parser("worker", help="Run persistent stdin/stdout framed worker (internal)")
    pw.add_argument("--worker-id", default="local")
    pw.add_argument("--device", default="cuda")

    pd = sub.add_parser("dispatch", help="Run LPT dynamic work-stealing suite across local/remote GPUs")
    _add_remote_flags(pd)
    pd.add_argument("--suite", choices=("continual_benchmark", "manifest"), required=True)
    pd.add_argument("--workers", choices=("both", "local", "remote"), default="local")
    pd.add_argument("--no-sync", action="store_true")
    pd.add_argument("--output", required=True)
    pd.add_argument("--resume", action="store_true")
    pd.add_argument("--manifest", default="")
    pd.add_argument("--tracks", default="")
    pd.add_argument("--arms", default="")
    pd.add_argument("--seeds", default=None)
    pd.add_argument("--data-dir", default="data/standard-cl")

    pt = sub.add_parser("pytest", help="Run local, verify-both, or sharded pytest")
    _add_remote_flags(pt)
    pt.add_argument("--mode", choices=("local", "verify-both", "shard"), default="local")
    pt.add_argument("--workers", choices=("both", "local", "remote"), default="local")
    pt.add_argument("--no-sync", action="store_true")
    pt.add_argument("--targets", nargs="*", default=[])
    return p


def main(argv: list[str] | None = None) -> int:
    """CLI main entry point."""
    args = build_parser().parse_args(argv)
    if args.cmd == "worker":
        cmd_worker(args)
        return 0
    cfg = RemoteConfig(
        host=args.host,
        key=args.key,
        known_hosts=args.known_hosts,
        remote_root=args.remote_root,
        remote_python=args.remote_python,
    )
    inc_ev = tuple(s.strip() for s in args.include_evidence.split(",") if s.strip())
    if args.cmd == "sync":
        sync_to_remote(cfg, include_evidence=inc_ev, verbose=True)
        return 0
    if args.cmd == "status":
        cmd_status(cfg, include_evidence=inc_ev)
        return 0
    if args.cmd == "dispatch":
        _fill_suite_defaults(args)
        cmd_dispatch(cfg, args)
        return 0
    if args.cmd == "pytest":
        return cmd_pytest(cfg, args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
