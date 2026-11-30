"""Optional LAN SSH incremental ZIP sync, SHA-256 verification, and GPU host status."""

from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Any
import zipfile

from .protocol import ROOT

DEFAULT_HOST = os.environ.get("AGI_REMOTE_HOST", "Jerry@192.168.0.120")
DEFAULT_KEY = os.environ.get("AGI_REMOTE_KEY", str(Path.home() / ".ssh" / "agi_lan_20261114"))
DEFAULT_KNOWN_HOSTS = os.environ.get(
    "AGI_REMOTE_KNOWN_HOSTS",
    str(ROOT / "data" / "seed-evolution" / "transfer" / "desk-t3c3gmf-known-hosts"),
)
DEFAULT_REMOTE_ROOT = os.environ.get("AGI_REMOTE_ROOT", r"C:\agi")
DEFAULT_REMOTE_PYTHON = os.environ.get("AGI_REMOTE_PYTHON", r"C:\agi\.venv\Scripts\python.exe")


class RemoteConfig:
    """Connection parameters for the optional LAN Windows compute host."""

    def __init__(
        self,
        *,
        host: str = DEFAULT_HOST,
        key: str = DEFAULT_KEY,
        known_hosts: str = DEFAULT_KNOWN_HOSTS,
        remote_root: str = DEFAULT_REMOTE_ROOT,
        remote_python: str = DEFAULT_REMOTE_PYTHON,
    ) -> None:
        self.host = host
        self.key = key
        self.known_hosts = known_hosts
        self.remote_root = remote_root
        self.remote_python = remote_python

    def ssh_base(self) -> list[str]:
        return [
            "ssh.exe",
            "-T",
            "-i",
            str(self.key),
            "-o",
            f"UserKnownHostsFile={self.known_hosts}",
            "-o",
            "StrictHostKeyChecking=yes",
            "-o",
            "BatchMode=yes",
            self.host,
        ]


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file in 1 MiB chunks."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def collect_sync_whitelist(
    root: Path = ROOT,
    *,
    include_evidence: tuple[str, ...] = (),
) -> dict[str, Path]:
    """Collect active compute source/test files (never historical docs or data/)."""
    files: dict[str, Path] = {}
    candidates: list[Path] = [root / "scripts" / "dual_gpu.py"]
    sched_dir = root / "scripts" / "scheduler"
    if sched_dir.is_dir():
        candidates.extend(sorted(sched_dir.glob("*.py")))
    pg_dir = root / "experiments" / "pulse_game"
    if pg_dir.is_dir():
        candidates.extend(sorted(pg_dir.glob("*.py")))
        kernels_dir = pg_dir / "cuda_kernels"
        if kernels_dir.is_dir():
            candidates.extend(sorted(kernels_dir.glob("*.py")))
        tests_dir = pg_dir / "tests"
        if tests_dir.is_dir():
            candidates.extend(sorted(tests_dir.glob("*.py")))
    for ev_name in include_evidence:
        ev_clean = ev_name.strip().strip("/\\")
        if not ev_clean:
            continue
        ev_dir = root / "docs" / "evidence" / ev_clean
        if ev_dir.is_dir():
            for p in sorted(ev_dir.rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts and "logs" not in p.parts:
                    candidates.append(p)
    for p in candidates:
        if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc":
            rel = p.relative_to(root).as_posix()
            files[rel] = p
    return files


def _remote_run_script(cfg: RemoteConfig, script_src: str, *, binary_stdin: bytes | None = None) -> str:
    cmd = cfg.ssh_base() + [f"cd /d {cfg.remote_root} && {cfg.remote_python} -B -"]
    if binary_stdin is None:
        proc = subprocess.run(
            cmd,
            input=script_src,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        stdout_txt = proc.stdout
        stderr_txt = proc.stderr
    else:
        proc = subprocess.run(
            cmd,
            input=script_src.encode("utf-8") + binary_stdin,
            capture_output=True,
            check=False,
        )
        stdout_txt = proc.stdout.decode("utf-8", errors="replace")
        stderr_txt = proc.stderr.decode("utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(
            f"Remote SSH command failed (rc={proc.returncode}):\nSTDOUT:\n{stdout_txt}\nSTDERR:\n{stderr_txt}"
        )
    return stdout_txt


def _remote_run_zip_unpack(cfg: RemoteConfig, zip_bytes: bytes) -> dict[str, str]:
    remote_root_escaped = cfg.remote_root.replace("\\", "\\\\")
    one_liner = (
        "import hashlib,io,json,os,pathlib,sys,tempfile,zipfile;"
        f"root=pathlib.Path('{remote_root_escaped}');"
        "zf=zipfile.ZipFile(io.BytesIO(sys.stdin.buffer.read()));"
        "res={};"
        "[("
        "dst:=root/name,"
        "dst.parent.mkdir(parents=True,exist_ok=True),"
        "data:=zf.read(name),"
        "fd_tmp:=tempfile.mkstemp(prefix='.sync_',dir=str(dst.parent)),"
        "os.write(fd_tmp[0],data),"
        "os.close(fd_tmp[0]),"
        "os.replace(fd_tmp[1],dst),"
        "res.__setitem__(name,hashlib.sha256(data).hexdigest())"
        ") for name in zf.namelist()];"
        "print(json.dumps(res))"
    )
    cmd = cfg.ssh_base() + [f'cd /d {cfg.remote_root} && {cfg.remote_python} -B -c "{one_liner}"']
    proc = subprocess.run(cmd, input=zip_bytes, capture_output=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Remote ZIP unpack failed (rc={proc.returncode}):\n"
            f"{proc.stdout.decode(errors='replace')}\n{proc.stderr.decode(errors='replace')}"
        )
    return json.loads(proc.stdout.decode("utf-8").strip().splitlines()[-1])


def query_remote_hashes(cfg: RemoteConfig, rel_paths: list[str]) -> dict[str, str | None]:
    """Return SHA-256 hex digests for `rel_paths` on the remote host."""
    payload_json = json.dumps(rel_paths)
    script = f"""
import hashlib, json, pathlib
root = pathlib.Path({cfg.remote_root!r})
rels = json.loads({payload_json!r})
out = {{}}
for rel in rels:
    p = root / rel
    if p.is_file():
        h = hashlib.sha256()
        with p.open('rb') as f:
            while True:
                b = f.read(1 << 20)
                if not b:
                    break
                h.update(b)
        out[rel] = h.hexdigest()
    else:
        out[rel] = None
print(json.dumps(out))
"""
    raw = _remote_run_script(cfg, script).strip().splitlines()[-1]
    return json.loads(raw)


def sync_to_remote(
    cfg: RemoteConfig,
    *,
    include_evidence: tuple[str, ...] = (),
    verbose: bool = True,
) -> dict[str, Any]:
    """Incrementally sync whitelisted active compute files to remote via single ZIP SSH stream."""
    t0 = time.perf_counter()
    files = collect_sync_whitelist(ROOT, include_evidence=include_evidence)
    local_hashes = {rel: sha256_file(path) for rel, path in files.items()}
    remote_hashes = query_remote_hashes(cfg, list(files.keys()))

    dirty = [rel for rel, lh in local_hashes.items() if remote_hashes.get(rel) != lh]
    if not dirty:
        dt = time.perf_counter() - t0
        if verbose:
            print(f"[sync] 0 changed / {len(files)} verified identical ({dt:.2f}s)", flush=True)
        return {"total_files": len(files), "updated": [], "elapsed_s": round(dt, 3)}

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in dirty:
            zf.write(files[rel], arcname=rel)
    zip_bytes = buf.getvalue()

    verified = _remote_run_zip_unpack(cfg, zip_bytes)
    for rel in dirty:
        if verified.get(rel) != local_hashes[rel]:
            raise RuntimeError(
                f"SHA-256 verification mismatch after sync on {rel}: {verified.get(rel)} != {local_hashes[rel]}"
            )

    dt = time.perf_counter() - t0
    if verbose:
        print(
            f"[sync] updated {len(dirty)}/{len(files)} files ({len(zip_bytes)} B zipped) in {dt:.2f}s: {dirty}",
            flush=True,
        )
    return {
        "total_files": len(files),
        "updated": dirty,
        "zip_bytes": len(zip_bytes),
        "elapsed_s": round(dt, 3),
    }


def _collect_host_status() -> dict[str, Any]:
    import torch

    dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    cc = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (0, 0)
    env_cache = os.environ.get("AGI_NVRTC_CACHE_DIR", "").strip()
    cache_dir = Path(env_cache) if env_cache else (Path(tempfile.gettempdir()) / "agi_nvrtc_cache")
    cubin_cnt = 0
    ptx_cnt = 0
    cache_bytes = 0
    if cache_dir.is_dir():
        for p in cache_dir.iterdir():
            if p.is_file():
                if p.suffix == ".cubin":
                    cubin_cnt += 1
                    cache_bytes += p.stat().st_size
                elif p.suffix == ".ptx":
                    ptx_cnt += 1
                    cache_bytes += p.stat().st_size
    return {
        "gpu": dev_name,
        "cc": f"sm_{cc[0]}{cc[1]}",
        "cache_dir": str(cache_dir),
        "cubin_files": cubin_cnt,
        "ptx_files": ptx_cnt,
        "cache_kb": round(cache_bytes / 1024.0, 1),
    }


def cmd_status(cfg: RemoteConfig, *, include_evidence: tuple[str, ...]) -> dict[str, Any]:
    """Inspect local and remote GPU status, NVRTC cache stats, and file sync diff."""
    local_info = _collect_host_status()
    remote_py = (
        "import json, sys; sys.path.insert(0, '.'); "
        "from scripts.dual_gpu import _collect_host_status; "
        "print(json.dumps(_collect_host_status()))"
    )
    remote_raw = _remote_run_script(cfg, remote_py).strip().splitlines()[-1]
    remote_info = json.loads(remote_raw)

    files = collect_sync_whitelist(ROOT, include_evidence=include_evidence)
    local_hashes = {rel: sha256_file(path) for rel, path in files.items()}
    remote_hashes = query_remote_hashes(cfg, list(files.keys()))
    out_of_sync = [rel for rel, lh in local_hashes.items() if remote_hashes.get(rel) != lh]

    res = {
        "local": local_info,
        "remote": remote_info,
        "sync_checked": len(files),
        "out_of_sync": out_of_sync,
    }
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return res
