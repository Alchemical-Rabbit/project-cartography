"""Checkpoint, source and subject manifests (hashes) for Cartography III.

  manifest/theta_checkpoints.v1.json   Theta HF revisions; sha256 of every downloaded file (downloaded sizes only: 200M; 1B under Addendum A1; 3B never fetched)
  manifest/theta_source.v1.json        upstream commit, vendored files (sha256), excluded files and why
  manifest/subject_bytes.v1.json       Qwen4 bytes read: Q4 shards (Vivisection checkpoint record), BF16 GGUF
                                       header/index sha256 + sha256 of each exact tensor byte range read
No full-file hash of the 113 GB BF16 GGUF is computed (storage-throughput constraint); its Engram table
was hashed in the external-checkpoint addendum and is referenced.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wsa_common as W  # noqa: E402
import theta_runtime as TR  # noqa: E402
import gguf_adapter as A  # noqa: E402
import recurrent_timescales as RT  # noqa: E402

MAN = W.WSA / "manifest"


def _rel(p: Path) -> str:
    return str(p.relative_to(W.WSA))


def range_sha(path: str, a: int, b: int) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        os.posix_fadvise(f.fileno(), a, b - a, os.POSIX_FADV_SEQUENTIAL)
        f.seek(a)
        left = b - a
        while left:
            chunk = f.read(min(left, 1 << 24))
            h.update(chunk); left -= len(chunk)
    return h.hexdigest()


def theta_checkpoints():
    out = {"manifest": "theta_checkpoints/1", "checkpoints": {}}
    for size, m in TR.CHECKPOINTS.items():
        d = W.EXTERNAL / "hf" / f"theta-{size}"
        e = {k: v for k, v in m.items()}
        e["downloaded"] = d.exists()
        if d.exists():
            e["files"] = [{"path": str(p.relative_to(d)), "bytes": p.stat().st_size, "sha256": W.sha256_file(p)}
                          for p in sorted(d.rglob("*")) if p.is_file()]
        out["checkpoints"][size] = e
    out["lape_store"] = TR.LAPE_SHA256
    return out


def theta_source():
    v = W.WSA / "vendor"
    return {"manifest": "theta_source/1", "upstream": "github.com/weightspacelabs/theta",
            "commit": W.git_head(W.EXTERNAL / "theta-src") if (W.EXTERNAL / "theta-src").exists() else None,
            "license": "MIT (vendor/theta_core/LICENSE)",
            "vendored": [{"path": _rel(p), "sha256": W.sha256_file(p)} for p in sorted((v / "theta_core").rglob("*.py"))],
            "not_vendored": {"configuration.py / modeling.py / pipeline_weight_space.py":
                             "transformers / diffusers / hf_hub_download wrappers; not needed for offline encode/decode"},
            "vendored_md_sha256": W.sha256_file(v / "VENDORED.md")}


def subject_bytes():
    import carto_common as C
    ck = json.loads((W.ROOT / "project-vivisection" / "runs" / "checkpoint.json").read_text())
    idx = C.tensor_index("bf16")
    path0 = next(iter(idx.values()))[0]
    first = min(int(t.data_offset) for _, t in idx.values())
    st = os.stat(path0)
    out = {"manifest": "subject_bytes/1",
           "q4_shards": [{"file": Path(f["path"]).name, "bytes": f["size"], "sha256": f["sha256"]} for f in ck["files"]],
           "q4_record": "project-vivisection runs/checkpoint.json (hashed at Vivisection qualification)",
           "bf16": {"file": Path(path0).name, "bytes": st.st_size, "mtime_ns": st.st_mtime_ns,
                    "header_and_index_bytes": first, "header_and_index_sha256": range_sha(path0, 0, first),
                    "engram_table": "per_layer_token_embd hashed in external_checkpoint/results/engram_bf16_fullhash.json"},
           "bf16_tensor_ranges": []}
    names = []
    for L in [1, 7, 13, 19, 24, 28, 34, 39]:
        names += [f"blk.{L}.ffn_{r}_exps.weight" for r in ("gate", "up", "down")]
        names += [f"blk.{L}.ffn_{r}_shexp.weight" for r in ("gate", "up", "down")]
    for L in RT.REC:
        names += [f"blk.{L}.attn_qkv_gate.weight", f"blk.{L}.ssm_beta_alpha.weight", f"blk.{L}.ssm_a", f"blk.{L}.ssm_dt.bias"]
    names += ["blk.0.hc_attn_down_inject.weight", "blk.0.hc_attn_norm.weight"]
    from atlas_lib import ROSTER_EXPERTS
    for n in names:
        p, t = idx[n]
        a, nb = int(t.data_offset), int(t.n_bytes)
        if "_exps" in n:      # only the roster experts' rows were read
            per = nb // 256
            for e in ROSTER_EXPERTS:
                out["bf16_tensor_ranges"].append({"tensor": n, "expert": e, "byte_range": [a + e * per, a + (e + 1) * per],
                                                  "sha256": range_sha(p, a + e * per, a + (e + 1) * per)})
        else:
            out["bf16_tensor_ranges"].append({"tensor": n, "byte_range": [a, a + nb], "sha256": range_sha(p, a, a + nb)})
    return out


def main():
    MAN.mkdir(exist_ok=True)
    for name, fn in (("theta_checkpoints.v1.json", theta_checkpoints), ("theta_source.v1.json", theta_source),
                     ("subject_bytes.v1.json", subject_bytes)):
        obj = fn()
        obj["provenance"] = W.provenance(__file__, {})
        (MAN / name).write_text(json.dumps(W._clean(obj), indent=1).replace(str(Path.home()), "~"))
        print("wrote", name)


if __name__ == "__main__":
    main()
