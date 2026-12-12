"""Fetch one pinned Theta checkpoint into external/hf/theta-<size>/ (only when PROTOCOL.md §8 justifies it).

Downloads exactly: config.json, README.md, model/config.json, model/model.safetensors at the pinned revision.
The model file is streamed, sha256-verified against theta_runtime.CHECKPOINTS and deleted on mismatch.
The LAPE store is not fetched again (byte-identical across sizes; read from theta-200M). No code is downloaded.
Usage: python fetch_theta.py 1B
"""
from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wsa_common as W  # noqa: E402
import theta_runtime as TR  # noqa: E402

UA = {"User-Agent": "cartography-wsa/0.1 (research; read-only)"}


def fetch(repo: str, rev: str, path: str, dest: Path) -> str:
    url = f"https://huggingface.co/{repo}/resolve/{rev}/{path}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 22):
            f.write(chunk); h.update(chunk)
    tmp.rename(dest)
    return h.hexdigest()


def main(size: str):
    m = TR.CHECKPOINTS[size]
    d = W.EXTERNAL / "hf" / f"theta-{size}"
    log = {"size": size, "repo": m["repo"], "revision": m["revision"], "files": {}}
    for p in ("config.json", "README.md", "model/config.json", "model/model.safetensors"):
        dest = d / p
        if dest.exists() and p != "model/model.safetensors":
            continue
        if dest.exists():
            digest = W.sha256_file(dest)
        else:
            digest = fetch(m["repo"], m["revision"], p, dest)
        log["files"][p] = {"sha256": digest, "bytes": dest.stat().st_size}
    if log["files"]["model/model.safetensors"]["sha256"] != m["model_sha256"]:
        (d / "model" / "model.safetensors").unlink()
        raise SystemExit(f"sha256 mismatch for {size}; file removed")
    cfg = json.loads((d / "model" / "config.json").read_text())
    log["model_config_excerpt"] = {k: v for k, v in cfg.items() if not isinstance(v, (dict, list))}
    W.write_json(f"fetch_theta_{size}.json", log, __file__)


if __name__ == "__main__":
    main(sys.argv[1])
