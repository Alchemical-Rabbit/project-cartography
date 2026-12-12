"""Shared paths, provenance, resource accounting and JSON output for Cartography III.

Policy (enforced here, recorded in every result):
* CPU by default: ``CUDA_VISIBLE_DEVICES`` is forced empty before torch is imported unless
  ``WSA_DEVICE=cuda`` is set explicitly (user-authorized Theta-1B GPU benchmark, §10 item 14; strict fp32,
  deterministic kernels; GPU latents are cached separately and never replace the CPU primary results).
* Bounded threads (``WSA_THREADS``, default 16 of the machine's 64).
* No subject-model inference. Qwen4 weights are only read (memory-mapped GGUF) and
  copied into bounded in-memory arrays. Nothing is written outside weightspace_atlas/.
* Third-party bytes live in weightspace_atlas/external/ (git-ignored). The vendored
  Theta core (vendor/theta_core) was read before any execution; see vendor/VENDORED.md.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

DEVICE = os.environ.get("WSA_DEVICE", "cpu")
if DEVICE == "cpu":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
else:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # required by torch.use_deterministic_algorithms
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
THREADS = int(os.environ.get("WSA_THREADS", "16"))
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, str(THREADS))          # effective if numpy/torch are not yet imported

import numpy as np  # noqa: E402
from threadpoolctl import threadpool_limits as _tpl  # noqa: E402

_BLAS_CAP = _tpl(limits=THREADS)                     # covers BLAS/OpenMP pools already loaded (e.g. numpy imported first)

WSA = Path(__file__).resolve().parent.parent
CARTO = WSA.parent
ROOT = CARTO.parent
EXTERNAL = WSA / "external"
RESULTS = WSA / "results"
RESULTS.mkdir(exist_ok=True)
CACHE = EXTERNAL / "cache"          # derived, regenerable arrays (latents etc.); git-ignored
CACHE.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(WSA / "vendor"))
sys.path.insert(0, str(CARTO / "scripts"))
sys.path.insert(0, str(CARTO / "external_checkpoint" / "scripts"))


REPOS = {
    "project-cartography": CARTO,
    "project-vivisection": ROOT / "project-vivisection",
    "project-mri": ROOT / "project-mri",
    "audit": ROOT / "audit",
    "computational-assays": ROOT / "computational-assays",
}

_T0 = time.time()


def git_head(path: Path) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:  # pragma: no cover
        return None


def sha256_file(path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha(b: bytes | str) -> str:
    return hashlib.sha256(b.encode() if isinstance(b, str) else b).hexdigest()


def resources() -> dict:
    ru = resource.getrusage(resource.RUSAGE_SELF)
    rc = resource.getrusage(resource.RUSAGE_CHILDREN)     # waited-for children only; forkserver pool workers are excluded
    return {"wall_seconds": round(time.time() - _T0, 2),
            "cpu_user_seconds": round(ru.ru_utime, 1), "cpu_system_seconds": round(ru.ru_stime, 1),
            "cpu_children_user_seconds": round(rc.ru_utime, 1),
            "cpu_pool_workers_seconds": round(float(getattr(sys.modules.get("features"), "POOL_CPU_SECONDS", 0.0)), 1),
            "peak_rss_gib": round(ru.ru_maxrss / 2**20, 3), "threads": THREADS, **_gpu_resources()}


def _gpu_resources() -> dict:
    if DEVICE == "cpu":
        return {}
    t = sys.modules.get("torch")
    if t is None or not t.cuda.is_available():
        return {"device": DEVICE}
    return {"device": DEVICE, "gpu": t.cuda.get_device_name(0),
            "gpu_peak_allocated_gib": round(t.cuda.max_memory_allocated() / 2**30, 3)}


def provenance(script: str, extra: dict | None = None) -> dict:
    p = Path(script).resolve()
    out = {
        "script": str(p.relative_to(CARTO)),
        "script_sha256": sha256_file(p),
        "repos": {k: git_head(v) for k, v in REPOS.items()},
        "utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "gpu_used": False,
        "subject_model_inference_used": False,
        "checkpoint_modified": False,
        "resources": resources(),
    }
    try:
        import torch
        out["torch"] = torch.__version__
        out["torch_threads"] = torch.get_num_threads()
    except Exception:  # pragma: no cover
        pass
    if extra:
        out.update(extra)
    return out


class _Enc(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        if isinstance(o, (set, frozenset)):
            return sorted(o)
        return super().default(o)


def _clean(o):
    if isinstance(o, float):
        return None if not np.isfinite(o) else o
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, np.floating):
        return _clean(float(o))
    return o


def write_json(name: str, obj: dict, script: str, extra_prov: dict | None = None) -> Path:
    path = RESULTS / name
    obj = {"provenance": provenance(script, extra_prov), **obj}
    path.write_text(json.dumps(_clean(obj), indent=1, cls=_Enc, sort_keys=False) + "\n")
    with open(RESULTS / "resources.jsonl", "a") as f:
        f.write(json.dumps({"result": name, "script": Path(script).name,
                            "utc": obj["provenance"]["utc"], **resources()}) + "\n")
    print(f"wrote {path.relative_to(CARTO)}  {resources()}", flush=True)
    return path


def q(a, ps=(5, 25, 50, 75, 95)) -> dict:
    a = np.asarray(a, dtype=np.float64)
    return {str(p): float(np.quantile(a, p / 100)) for p in ps} if a.size else {}


def spearman(x, y) -> float:
    from scipy.stats import spearmanr
    return float(spearmanr(x, y).statistic)
