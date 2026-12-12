"""Fetch only the PLE25 artifacts needed for verification (cached, logged).

Downloads, from pinned revisions:
  * Cyronius/Qwen4-35B-A3B-PLE25-GGUF @ PLE25_REV: README, evaluation.json, patch_runtime.py,
    LICENSE, the 20 MB retention bitmap, the first 8 MiB of the packed table GGUF (header),
    the 16 head-fallback rows, and 24 deterministic blocks of 256 packed rows;
  * unsloth/Qwen4-35B-A3B-GGUF @ UNSLOTH_REV (the source main shard PLE25 names): the first
    32 MiB of shard 1 (header) and three 16 KiB windows of every tensor's data.

The 2.88 GB packed table and the 23.7 GB source shard are never downloaded whole.
Nothing downloaded is executed. Every request is logged with its range and SHA-256.
Re-running reuses cached files.
"""
from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import census_common as CC  # noqa: E402
import gguf_head as G  # noqa: E402

EXT = CC.EXTERNAL
PLE25_REPO = "Cyronius/Qwen4-35B-A3B-PLE25-GGUF"
PLE25_REV = "29e34724eea409b6ec7cdb85a1c0f269f486561c"
UNSLOTH_REPO = "unsloth/Qwen4-35B-A3B-GGUF"
UNSLOTH_REV = "00b08184c5b2e4e98cb4c306ac95f86375950aa4"
SHARD1 = "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
TABLE = "Qwen4-PLE-Tool-Prompts-25.gguf"
UA = {"User-Agent": "engram-census/0.1 (research; ranged reads only)"}
ROW_BYTES = 72          # IQ4_NL, 128 values per row
N_BLOCKS, BLOCK_ROWS = 24, 256
WINDOW = 16384

LOG: list[dict] = []


def url(repo: str, rev: str, path: str) -> str:
    return f"https://huggingface.co/{repo}/resolve/{rev}/{path}"


def _final_url(u: str) -> str:
    req = urllib.request.Request(u, method="HEAD", headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.geturl()


def get(u: str, rng: tuple[int, int] | None = None) -> bytes:
    h = dict(UA)
    if rng is not None:
        h["Range"] = f"bytes={rng[0]}-{rng[1]}"
    req = urllib.request.Request(u, headers=h)
    with urllib.request.urlopen(req, timeout=300) as r:
        data = r.read()
    if rng is not None and len(data) != rng[1] - rng[0] + 1:
        raise IOError(f"short range read {len(data)} != {rng[1] - rng[0] + 1}")
    return data


def cached(path: Path, u: str, rng=None, log_url: str | None = None) -> bytes:
    if path.exists():
        data = path.read_bytes()
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = get(u, rng)
        path.write_bytes(data)
    LOG.append({"file": str(path.relative_to(CC.CENSUS)), "url": log_url or u.split("?")[0],
                "range": list(rng) if rng else None, "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest()})
    return data


def main() -> None:
    d = EXT / "ple25"
    api = cached(d / "api_model.json", f"https://huggingface.co/api/models/{PLE25_REPO}?blobs=true")
    meta = json.loads(api)
    for f in ("README.md", "evaluation.json", "patch_runtime.py", "LICENSE", "donor-tool-prompts-25.bits"):
        cached(d / f, url(PLE25_REPO, PLE25_REV, f))
    lfs = {s["rfilename"]: (s.get("lfs") or {}).get("sha256") for s in meta["siblings"]}
    bits_sha = hashlib.sha256((d / "donor-tool-prompts-25.bits").read_bytes()).hexdigest()
    assert bits_sha == lfs["donor-tool-prompts-25.bits"], "bitmap hash differs from the LFS record"

    table_url = url(PLE25_REPO, PLE25_REV, TABLE)
    fin = None
    head = cached(d / "table.head8M.bin", table_url, (0, 8 * 2**20 - 1))
    hdr = G.parse(head)
    t = hdr["tensors"][0]
    base = t["abs_offset"]
    n_packed = t["ne"][1]

    def table_range(path: Path, a: int, b: int) -> bytes:
        nonlocal fin
        if not path.exists() and fin is None:
            fin = _final_url(table_url)
        return cached(path, fin or table_url, (a, b), log_url=table_url)

    table_range(d / "rows" / "fallback_0-15.bin", base, base + 16 * ROW_BYTES - 1)
    n_ret = n_packed - 16
    starts = np.linspace(0, n_ret - BLOCK_ROWS, N_BLOCKS).astype(np.int64)
    blocks = []
    for s in starts:
        a = base + (16 + int(s)) * ROW_BYTES
        p = d / "rows" / f"packed_{16 + int(s)}_{BLOCK_ROWS}.bin"
        table_range(p, a, a + BLOCK_ROWS * ROW_BYTES - 1)
        blocks.append({"packed_first": 16 + int(s), "n": BLOCK_ROWS, "file": str(p.relative_to(CC.CENSUS))})

    # --- unsloth source shard 1 (pinned): header + three windows per tensor
    u = EXT / "unsloth"
    for tag, rev in (("00b08184", UNSLOTH_REV), ("main", "main")):
        cached(u / f"tree_{tag}.json", f"https://huggingface.co/api/models/{UNSLOTH_REPO}/tree/{rev}/UD-Q4_K_M")
    s1_url = url(UNSLOTH_REPO, UNSLOTH_REV, SHARD1)
    s1 = cached(u / "shard1_00b08184.head32M.bin", s1_url, (0, 32 * 2**20 - 1))
    s1h = G.parse(s1)
    wins = []
    for t in s1h["tensors"]:
        nb = t["n_bytes"]
        a0 = t["abs_offset"]
        if nb <= 3 * WINDOW:
            wins.append((t["name"], "all", a0, a0 + nb - 1))
        else:
            for tag, a in (("start", a0), ("mid", a0 + (nb // 2 // WINDOW) * WINDOW), ("end", a0 + nb - WINDOW)):
                wins.append((t["name"], tag, a, a + WINDOW - 1))
    s1_final = _final_url(s1_url)
    out_dir = u / "windows"
    out_dir.mkdir(parents=True, exist_ok=True)

    def fetch(w):
        name, tag, a, b = w
        p = out_dir / f"{a}_{b}.bin"
        if not p.exists():
            p.write_bytes(get(s1_final, (a, b)))
        return w, hashlib.sha256(p.read_bytes()).hexdigest()

    with ThreadPoolExecutor(16) as ex:
        res = list(ex.map(fetch, wins))
    LOG.append({"files": f"{out_dir.relative_to(CC.CENSUS)}/<a>_<b>.bin", "url": s1_url,
                "n_windows": len(res), "bytes": sum(b - a + 1 for (_, _, a, b), _ in res)})
    CC.write_json(EXT / "fetch_log.json", {
        "ple25": {"repo": PLE25_REPO, "revision": PLE25_REV, "lfs_sha256": lfs},
        "unsloth": {"repo": UNSLOTH_REPO, "revision": UNSLOTH_REV, "shard1": SHARD1},
        "packed_blocks": blocks,
        "windows": [{"tensor": n, "where": tg, "range": [a, b], "sha256": h} for (n, tg, a, b), h in res],
        "requests": LOG,
        "note": "ranged reads only; the packed table and source shard were not downloaded whole; nothing executed",
    }, script=__file__)
    print(f"fetched/cached {len(LOG)} artifacts + {len(res)} windows")


if __name__ == "__main__":
    main()
