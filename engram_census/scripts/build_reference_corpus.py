"""Corpus store C: a small, transparently sourced general reference (prose + code).

Purpose: workload-relative address frequency only. It is NOT used to infer the model's
training access distribution.

Sources (fixed, recorded with hashes):
  prose  WikiText-2 raw test split (Merity et al. 2016; CC BY-SA 3.0), the same file
         llama.cpp's scripts/get-wikitext-2.sh fetches (ggml-org/ci wikitext-2-raw-v1.zip).
         One sequence per article (split on top-level " = Title = " headings).
  python 24 pure-Python CPython 3.13 standard-library modules (PSF License 2.0) from the
         local interpreter, one sequence per file.
  js     the npm CLI's own lib/**/*.js from the local Node v22 install (Artistic License 2.0),
         first 120 files in sorted path order, one sequence per file.

Tokenizer: the pinned native llama.cpp vocabulary through computational-assays'
native/batch_tokenize (vocab-only load, CUDA hidden), encode(text, special=False).
Each document is its own sequence from rank 0 (Qwen4 adds no BOS).

Output: data/reference.{npz,records.jsonl.gz,store.json}
"""
from __future__ import annotations

import hashlib
import io
import os
import re
import sys
import sysconfig
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import census_common as CC  # noqa: E402

sys.path.insert(0, str(CC.ASSAYS / "src"))
from compassays.tokenization import NativeTokenizer  # noqa: E402

WIKI_URL = "https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip"
PY_MODULES = ["textwrap.py", "difflib.py", "heapq.py", "bisect.py", "fractions.py", "statistics.py",
              "functools.py", "dataclasses.py", "csv.py", "string.py", "shlex.py", "glob.py", "fnmatch.py",
              "calendar.py", "colorsys.py", "graphlib.py", "pprint.py", "reprlib.py", "copy.py", "queue.py",
              "json/encoder.py", "json/decoder.py", "collections/__init__.py", "argparse.py"]
NPM_LIB = Path(os.environ.get("NPM_LIB", str(CC.C.ROOT / "npm/lib")))
N_JS = 120


def wikitext() -> tuple[list[tuple[str, str]], dict]:
    d = CC.EXTERNAL / "reference"
    d.mkdir(parents=True, exist_ok=True)
    z = d / "wikitext-2-raw-v1.zip"
    if not z.exists():
        req = urllib.request.Request(WIKI_URL, headers={"User-Agent": "engram-census/0.1"})
        z.write_bytes(urllib.request.urlopen(req, timeout=120).read())
    raw = zipfile.ZipFile(io.BytesIO(z.read_bytes())).read("wikitext-2-raw/wiki.test.raw").decode("utf-8")
    parts = re.split(r"\n (?== [^=])", "\n" + raw)
    docs = []
    for p in parts:
        p = p.strip("\n")
        if not p.strip():
            continue
        m = re.match(r" ?= ([^=].*?) =", p)
        docs.append((m.group(1) if m else f"doc{len(docs)}", p))
    return docs, {"url": WIKI_URL, "zip_sha256": CC.C.sha256_file(z), "file": "wikitext-2-raw/wiki.test.raw",
                  "test_sha256": hashlib.sha256(raw.encode()).hexdigest(), "license": "CC BY-SA 3.0",
                  "citation": "Merity, Xiong, Bradbury, Socher (2016), Pointer Sentinel Mixture Models"}


def python_files() -> tuple[list[tuple[str, str]], dict]:
    lib = Path(sysconfig.get_paths()["stdlib"])
    docs, hashes = [], {}
    for m in PY_MODULES:
        t = (lib / m).read_text("utf-8")
        docs.append((m, t))
        hashes[m] = hashlib.sha256(t.encode()).hexdigest()
    return docs, {"stdlib": str(lib), "python": sys.version.split()[0], "license": "PSF License 2.0",
                  "files_sha256": hashes}


def js_files() -> tuple[list[tuple[str, str]], dict]:
    if not NPM_LIB.is_dir():
        raise FileNotFoundError("Set NPM_LIB to the npm CLI lib/ directory. See REPRODUCING.md.")
    files = sorted(NPM_LIB.rglob("*.js"))[:N_JS]
    docs, hashes = [], {}
    for f in files:
        rel = str(f.relative_to(NPM_LIB))
        t = f.read_text("utf-8")
        docs.append((rel, t))
        hashes[rel] = hashlib.sha256(t.encode()).hexdigest()
    return docs, {"root": str(NPM_LIB), "license": "Artistic License 2.0 (npm CLI)", "files_sha256": hashes}


def main() -> None:
    tok = NativeTokenizer()
    toks, recs, src = [], [], {}
    for kind, fn in (("prose", wikitext), ("python", python_files), ("javascript", js_files)):
        docs, meta = fn()
        src[kind] = meta
        for name, text in docs:
            ids = tok.encode(text, False)
            toks.append(np.asarray(ids, np.int32))
            recs.append({"seq_id": f"{kind}:{name}", "population": f"ref_{kind}", "origin_id": f"{kind}:{name}",
                         "n": len(ids), "task": kind, "ids_kind": "native_tokenizer_vocab_only"})
    lens = np.array([len(t) for t in toks], np.int64)
    offsets = np.concatenate([[0], np.cumsum(lens)])
    n = int(offsets[-1])
    arrays = {"tokens": np.concatenate(toks).astype(np.int32), "offsets": offsets,
              "segment": np.zeros(n, np.uint8), "region": np.full(n, CC.R["content_other"], np.uint8),
              "unit": np.full(n, -1, np.int16), "subspan": np.zeros(n, np.uint8)}
    for i, r in enumerate(recs):
        r["index"] = i
        r["offset"] = int(offsets[i])
    info = CC.save_store("reference", arrays, recs, {
        "population": "general reference (prose + code)", "sources": src,
        "tokenizer": {"binary": str(tok.binary), "gguf": str(tok.gguf), "fingerprint": tok.fingerprint},
        "purpose": "workload-relative frequency only; not the training distribution"})
    for k in src:
        print(k, sum(r["n"] for r in recs if r["population"] == f"ref_{k}"), "tokens",
              sum(r["population"] == f"ref_{k}" for r in recs), "docs")
    print("total", info["n_tokens"])


if __name__ == "__main__":
    main()
