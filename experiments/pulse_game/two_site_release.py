"""Package the sealed v1 data, reader, simulator and NumPy-only quickstart for transfer."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

from . import two_site_data


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "docs/evidence/two-site-v1"
V1_MANIFEST = "a111125df413659997d747f9512bde081c08302cd67ef3905abef8637de2287d"
SOURCE_FILES = (
    "LICENSE", "docs/two-site-v1.md", "experiments/pulse_game/__init__.py",
    "experiments/pulse_game/two_site_data.py", "experiments/pulse_game/two_site_env.py",
    "experiments/pulse_game/two_site_example.py", "experiments/pulse_game/two_site_data_audit.py",
)


def publish_new(path, payload):
    """Allow the same sealed release to be rebuilt, and flag an existing different release."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix="."+path.name+".", delete=False) as f:
        temporary = Path(f.name)
        try:
            f.write(payload)
            f.close()
            try:
                os.link(temporary, path)
            except FileExistsError:
                if path.read_bytes() != payload:
                    raise ValueError(f"Existing file contains a different release: {path}") from None
        finally:
            f.close()
            temporary.unlink(missing_ok=True)


def package(root=two_site_data.DEFAULT_ROOT, dest=OUTPUT):
    root, dest = Path(root), Path(dest)
    manifest = two_site_data.verify(root)
    raw = (root/"manifest.json").read_bytes()
    if sha256(raw).hexdigest() != V1_MANIFEST or manifest["profile"] != "full":
        raise ValueError("Portable v1 requires the registered full dataset")
    members = {"experiments/__init__.py": b"", "data/two-site-v1/manifest.json": raw,
               "requirements.txt": b"numpy>=1.24\n",
               "README.md": ("# 两地点闭环任务 v1\n\n"
                   "完整物化的训练、验证、拓展分片在 `data/two-site-v1/`。在解压根目录使用带 NumPy 的 Python。\n\n"
                   "```shell\npython -m experiments.pulse_game.two_site_data verify\n"
                   "python -m experiments.pulse_game.two_site_example\n```\n\n"
                   "[数据说明、事件协议和模型接入](docs/two-site-v1.md)\n").encode("utf8")}
    for name in SOURCE_FILES:
        members[name] = (ROOT/name).read_text(encoding="utf8").encode("utf8")
    for split in manifest["splits"].values():
        for shard in split["shards"]:
            content = (root/shard["path"]).read_bytes()
            if sha256(content).hexdigest() != shard["sha256"]:
                raise ValueError(f"Changed shard during packaging: {shard['path']}")
            members["data/two-site-v1/"+shard["path"]] = content
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        for name, content in sorted(members.items()):
            meta = ZipInfo(name, date_time=(2026,11,27,0,0,0))
            meta.create_system = 3
            meta.external_attr = 0o100644 << 16
            archive.writestr(meta, content, compress_type=ZIP_STORED if name.endswith(".npz") else ZIP_DEFLATED,
                             compresslevel=6)
    payload = buffer.getvalue()
    with ZipFile(BytesIO(payload)) as archive:
        if set(archive.namelist()) != members.keys() or any(archive.read(k) != value for k,value in members.items()):
            raise RuntimeError("Archive members differ from the verified source files")
    archive_name = "two-site-v1.zip"
    digest = sha256(payload).hexdigest()
    metadata = dict(dataset_id=manifest["dataset_id"], schema_version=manifest["schema_version"],
                    archive=archive_name, bytes=len(payload), sha256=digest, manifest_sha256=V1_MANIFEST,
                    splits={s:dict(lives=d["lives"], families=d["families"],
                                   visits=sum(f["visits"]*f["lives"] for f in d["shards"]))
                            for s,d in manifest["splits"].items()},
                    source_sha256={name:sha256(members[name]).hexdigest() for name in SOURCE_FILES})
    publish_new(dest/archive_name, payload)
    publish_new(dest/(archive_name+".sha256"), f"{digest}  {archive_name}\n".encode("ascii"))
    publish_new(dest/"release.json", (json.dumps(metadata, indent=2)+"\n").encode("utf8"))
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=two_site_data.DEFAULT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    print(json.dumps(package(args.root, args.output_dir), ensure_ascii=False))
