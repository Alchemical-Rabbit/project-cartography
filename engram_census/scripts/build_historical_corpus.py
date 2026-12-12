"""Corpus store A: historical Vivisection token tapes (exact archived token IDs).

Reads git-tracked files of project-vivisection (read-only). Never opens sealed material:
the paths in SEALED are refused explicitly. Never rebuilds IDs from rendered text, with
one documented exception: Phase III stored only archive text, so its IDs are the
canonical re-tokenisation Vivisection itself archived (flagged ``ids_kind``).

Sub-populations (population key -> sources):
  viv_p3_math        phase3/population/final/sites.jsonl                chat prompt + teacher-forced reasoning
  viv_p4_math        phase4/native/sources.jsonl                        prompt + stock sampled continuation
  viv_p5_reasoning   phase5/native/sources.jsonl                        prompt + stock sampled continuation
  viv_p55_closure    phase55/panel/roster.jsonl (+ cpu-jobs.jsonl)      prefixes through each closure site
  viv_p6_retrieval   phase6/subjects/{,rescue/}{screen,reserve}.jsonl   state prefix + primer + query (+ stock open)
  viv_p7_cardinality phase7/subjects/discovery.jsonl                    prompt (+ stock open)
  viv_p7r_cardinality phase7r/subjects/stage-a.jsonl, assays/stage-a.jsonl   prompt (+ stock open)
  viv_p7o_collections phase7o/subjects/{discovery,validation}[-queries].jsonl  prompt (+ stock open)
  viv_p8_membership  phase8/subjects/development.jsonl                  parent + branch suffix (+ stock open)

Intervention branches (surgery, forced arms, patched runtimes) are excluded: their
continuations were produced by a perturbed computation, not by the stock workload.

Per-token labels: region (chat scaffolding vs content, from the token stream itself),
segment (prompt_constructed / teacher_forced_archived / generated_stock / constructed_suffix),
focus (V.5 closure windows; Phase VI record spans).

Output: data/historical.{npz,records.jsonl.gz,store.json}; results/historical_corpus_checks.json
"""
from __future__ import annotations

import gzip
import hashlib
import json
import struct
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import census_common as CC  # noqa: E402
from census_common import R, S  # noqa: E402

V = CC.C.VIV
SEALED = [
    "phase7/subjects/confirmation.jsonl",
    "phase7r/subjects/stage-b-3.jsonl", "phase7r/subjects/stage-b-4.jsonl",
    "phase7r/subjects/stage-b-6.jsonl", "phase7r/subjects/stage-b-8.jsonl",
    "phase7r/subjects/causal-3.jsonl", "phase7r/subjects/causal-4.jsonl",
    "phase7r/subjects/causal-6.jsonl", "phase7r/subjects/causal-8.jsonl",
    "phase8/subjects/replication.jsonl",
]
IM_START, IM_END, THINK, END_THINK = 248045, 248046, 248068, 248069
NL = 198
SOURCES_READ: dict[str, str] = {}


def _open(rel: str):
    if rel in SEALED or "stage-b" in rel or "replication" in rel or "confirmation" in rel:
        raise PermissionError(f"refusing sealed/confirmation material: {rel}")
    p = V / rel
    SOURCES_READ[rel] = CC.C.sha256_file(p)
    return gzip.open(p, "rt") if rel.endswith(".gz") else open(p)


def jl(rel: str):
    with _open(rel) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def i32sha(ids) -> str:
    return hashlib.sha256(struct.pack(f"<{len(ids)}i", *ids)).hexdigest()


def chat_regions(ids: list[int], seg: np.ndarray) -> np.ndarray:
    """Token-level chat structure: delimiters, system text, think tags, cue, turn content.

    Constructed (prefilled) assistant-turn text outside a thought block -- "Answer: ",
    "Count: " and similar response cues -- is labelled answer_cue."""
    n = len(ids)
    reg = np.full(n, R["content_other"], np.uint8)
    role = None
    i = 0
    in_think = False
    after_empty_think = False
    while i < n:
        t = ids[i]
        if t == IM_START:
            reg[i] = R["chat_delimiter"]
            j = i + 1
            while j < n and ids[j] != NL:
                reg[j] = R["chat_delimiter"]
                j += 1
            name = CC.E.text_of(ids[i + 1:j]).strip()
            role = name
            if j < n:
                reg[j] = R["chat_delimiter"]
            i = j + 1
            in_think = False
            continue
        if t == IM_END:
            reg[i] = R["chat_delimiter"]
            if i + 1 < n and ids[i + 1] == NL:
                reg[i + 1] = R["chat_delimiter"]
                i += 1
            role = None
            i += 1
            continue
        if t == THINK:
            if i + 1 < n and ids[i + 1] == END_THINK:
                reg[i] = reg[i + 1] = R["empty_think"]
                i += 2
                if i < n and ids[i] == NL:
                    reg[i] = R["empty_think"]
                    i += 1
                after_empty_think = True
                continue
            reg[i] = R["think_delimiter"]
            in_think = True
            i += 1
            continue
        if t == END_THINK:
            reg[i] = R["think_delimiter"]
            in_think = False
            i += 1
            continue
        if after_empty_think:
            after_empty_think = False
            if CC.E.text_of(ids[i:i + 4]).startswith("Answer:"):
                k, acc = i, ""
                while k < n and len(acc) < len("Answer:"):
                    acc += CC.E.text_of([ids[k]])
                    reg[k] = R["answer_cue"]
                    k += 1
                if k < n and CC.E.text_of([ids[k]]) == " ":
                    reg[k] = R["answer_cue"]
                    k += 1
                i = k
                continue
        if role == "system":
            reg[i] = R["system_message"]
        elif role == "user":
            reg[i] = R["user_content"]
        elif role == "assistant":
            if in_think:
                reg[i] = R["reasoning_content"]
            elif seg[i] in (S["prompt_constructed"], S["constructed_suffix"]):
                reg[i] = R["answer_cue"]
            else:
                reg[i] = R["answer_content"]
        i += 1
    return reg


class Builder:
    def __init__(self):
        self.toks, self.segs, self.regs, self.focus, self.recs = [], [], [], [], []
        self.checks = defaultdict(Counter)

    def add(self, pop: str, seq_id: str, parts: list[tuple[list[int], int]], origin: str, meta: dict,
            focus: np.ndarray | None = None):
        ids = [int(t) for p, _ in parts for t in p]
        seg = np.concatenate([np.full(len(p), s, np.uint8) for p, s in parts]) if ids else np.zeros(0, np.uint8)
        self.toks.append(np.asarray(ids, np.int32))
        self.segs.append(seg)
        self.regs.append(chat_regions(ids, seg))
        self.focus.append(focus if focus is not None else np.zeros(len(ids), np.uint8))
        rec = {"seq_id": seq_id, "population": pop, "origin_id": origin, "n": len(ids),
               "n_by_segment": {CC.SEGMENTS[s]: int((seg == s).sum()) for s in np.unique(seg)}, **meta}
        self.recs.append(rec)
        self.checks[pop]["sequences"] += 1
        self.checks[pop]["tokens"] += len(ids)


def build(b: Builder) -> None:
    # ---- Phase III (archived text, canonical re-tokenisation recorded by Vivisection)
    for d in jl("phase3/population/final/sites.jsonl"):
        c = d["chat_tokens"]
        b.add("viv_p3_math", d["id"], [(d["tokens"][:c], S["prompt_constructed"]),
                                        (d["tokens"][c:], S["teacher_forced_archived"])],
              d["problem_id"], {"phase": "III", "family": d["family"], "ids_kind": "retokenized_archive_text",
                                "task": "math", "split": d.get("split")})
    # ---- Phase IV / V stock sources
    sources = {}
    for rel, pop, ph in (("phase4/native/sources.jsonl", "viv_p4_math", "IV"),
                         ("phase5/native/sources.jsonl", "viv_p5_reasoning", "V")):
        for d in jl(rel):
            sources[d["generation_id"]] = d
            b.add(pop, d["generation_id"], [(d["prompt_ids"], S["prompt_constructed"]),
                                            (d["tokens"], S["generated_stock"])],
                  d["question_id"], {"phase": ph, "ids_kind": "native_ids", "task": "math" if ph == "IV" else "reasoning",
                                     "stop": d.get("stop"), "split": d.get("split")})
    # ---- Phase V.5 closure sites (prefix through the site; focus = 32 preceding inputs + site)
    for d in jl("phase55/panel/roster.jsonl"):
        s = sources[d["generation_id"]]
        full = s["prompt_ids"] + s["tokens"]
        a = d["absolute_input_position"]
        ok = full[a] == d["original_token"] and a == len(s["prompt_ids"]) + d["source_token_index"]
        b.checks["viv_p55_closure"]["site_join_ok"] += bool(ok)
        npre = len(s["prompt_ids"])
        foc = np.zeros(a + 1, np.uint8)
        foc[max(0, a - 32):a + 1] = 1
        b.add("viv_p55_closure", d["site_id"], [(full[:npre], S["prompt_constructed"]),
                                                (full[npre:a + 1], S["generated_stock"])],
              d["question_id"], {"phase": "V.5", "ids_kind": "native_ids", "task": "thought_closure",
                                 "role": d["role"], "site_position": a, "generation_id": d["generation_id"]},
              focus=foc)
    for rel in ("phase55/panel/cpu-jobs.jsonl",):
        seen = set()
        for d in jl(rel):
            if d["generation_id"] in seen:
                continue
            seen.add(d["generation_id"])
            n = len(d["prompt"]) + len(d["prefix"])
            foc = np.zeros(n, np.uint8)
            foc[max(0, n - 33):] = 1
            b.add("viv_p55_closure", d["generation_id"], [(d["prompt"], S["prompt_constructed"]),
                                                          (d["prefix"], S["generated_stock"])],
                  d["question_id"], {"phase": "V.5", "ids_kind": "native_ids", "task": "thought_closure",
                                     "role": d.get("role"), "generation_id": d["generation_id"], "cpu_trajectory": True},
                  focus=foc)
    # ---- Phase VI retrieval subjects (+ stock open continuations from the discovery run)
    opens6 = {}
    for d in jl("phase6/native/discovery/results.jsonl"):
        if d.get("rec") == "stock" and d.get("attn") == "none" and d["subject_id"] not in opens6:
            op = d.get("open") or []
            if isinstance(op, list) and op and "tokens" in op[0]:
                opens6[d["subject_id"]] = op[0]["tokens"]
    seen6 = set()
    for rel in ("phase6/subjects/screen.jsonl", "phase6/subjects/reserve.jsonl",
                "phase6/subjects/rescue/screen.jsonl", "phase6/subjects/rescue/reserve.jsonl"):
        for d in jl(rel):
            if d["id"] in seen6:
                continue
            seen6.add(d["id"])
            s = sources[d["generation_id"]]
            full = s["prompt_ids"] + s["tokens"]
            pre = full[:d["prefix_len"]]
            b.checks["viv_p6_retrieval"]["prefix_sha_ok"] += i32sha(pre) == d["prefix_sha256"]
            npre = len(s["prompt_ids"])
            parts = [(pre[:npre], S["prompt_constructed"]), (pre[npre:], S["generated_stock"]),
                     (d["primer_tokens"], S["constructed_suffix"]), (d["prompt_tokens"], S["constructed_suffix"])]
            gen = opens6.get(d["id"])
            if gen:
                parts.append((gen, S["generated_stock"]))
                b.checks["viv_p6_retrieval"]["with_stock_open"] += 1
            n = sum(len(p) for p, _ in parts)
            foc = np.zeros(n, np.uint8)
            spans = {}
            for rs in d["record_spans"]:
                code = {"target": 1, "foil": 2, "distractor": 3, "collateral": 4}.get(rs["role"], 5)
                foc[[p for p in rs["positions"] if p < n]] = code
                spans.setdefault(rs["role"], []).append(rs["positions"])
            b.add("viv_p6_retrieval", d["id"], parts, f"{d['question_id']}|{d['template']}",
                  {"phase": "VI", "ids_kind": "native_ids", "task": "retrieval", "split": d["split"],
                   "template": d["template"], "pair_id": d["pair_id"], "generation_id": d["generation_id"],
                   "primary_query_position": d["primary_query_position"], "record_spans": spans,
                   "focus_codes": {"1": "target", "2": "foil", "3": "distractor", "4": "collateral", "5": "other"}},
                  focus=foc)
    # ---- Phase VII discovery histories
    opens = {d["source_id"]: d["open"]["ids"] for d in jl("phase7/native/discovery-stock/results.jsonl")}
    for d in jl("phase7/subjects/discovery.jsonl"):
        parts = [(d["prompt_ids"], S["prompt_constructed"])]
        if d["source_id"] in opens:
            parts.append((opens[d["source_id"]], S["generated_stock"]))
        b.add("viv_p7_cardinality", d["source_id"], parts, d["source_id"],
              {"phase": "VII", "ids_kind": "native_ids", "task": "cardinality", "template": d["template_id"],
               "split": d["split"]})
    # ---- Phase VII-R stage A (subjects + direct assays)
    o_cnt = {d["source_id"]: d["open"]["ids"] for d in jl("phase7r/native/stage-a-count/results.jsonl") if "open" in d}
    o_as = {d["source_id"]: d["open"]["ids"] for d in jl("phase7r/native/stage-a-assays/results.jsonl") if "open" in d}
    for rel, opens_, kind in (("phase7r/subjects/stage-a.jsonl", o_cnt, "count"),
                              ("phase7r/assays/stage-a.jsonl", o_as, "assay")):
        for d in jl(rel):
            parts = [(d["prompt_ids"], S["prompt_constructed"])]
            if d["source_id"] in opens_:
                parts.append((opens_[d["source_id"]], S["generated_stock"]))
                b.checks["viv_p7r_cardinality"]["with_stock_open"] += 1
            b.add("viv_p7r_cardinality", d["source_id"], parts, d["base_id"],
                  {"phase": "VII-R", "ids_kind": "native_ids", "task": d.get("task", "count"), "kind": kind,
                   "template": d["template_id"], "edit_length": d.get("edit_length"), "split": d["split"]})
    # ---- Phase VII-O discovery + validation (paths and queries)
    for split in ("discovery", "validation"):
        op = {d["source_id"]: d["open"]["ids"] for d in jl(f"phase7o/native/{split}/results.jsonl")}
        for rel in (f"phase7o/subjects/{split}.jsonl", f"phase7o/subjects/{split}-queries.jsonl"):
            for d in jl(rel):
                parts = [(d["prompt_ids"], S["prompt_constructed"])]
                if d["source_id"] in op:
                    parts.append((op[d["source_id"]], S["generated_stock"]))
                    b.checks["viv_p7o_collections"]["with_stock_open"] += 1
                b.add("viv_p7o_collections", d["source_id"], parts, f"{split}|{d['base_id']}",
                      {"phase": "VII-O", "ids_kind": "native_ids", "task": d.get("task") or d.get("query_type"),
                       "template": d["template_id"], "trajectory": d.get("trajectory"), "split": split})
    # ---- Phase VIII development: parent + branch suffix + stock open
    op8, sha8 = {}, {}
    for d in jl("phase8/native/development/results.jsonl.gz"):
        op8[d["branch_id"]] = d["open"]["ids"]
        sha8[d["branch_id"]] = d["prompt_sha256"]
    for d in jl("phase8/subjects/development.jsonl"):
        for br in d["branches"]:
            ids = d["parent_ids"] + br["suffix_ids"]
            if br["branch_id"] in sha8:
                b.checks["viv_p8_membership"]["prompt_sha_ok"] += i32sha(ids) == sha8[br["branch_id"]]
            parts = [(d["parent_ids"], S["prompt_constructed"]), (br["suffix_ids"], S["constructed_suffix"])]
            if br["branch_id"] in op8:
                parts.append((op8[br["branch_id"]], S["generated_stock"]))
            b.add("viv_p8_membership", br["branch_id"], parts, d["base_id"],
                  {"phase": "VIII", "ids_kind": "native_ids", "task": br["kind"], "path": d["path"],
                   "parent_id": d["parent_id"], "language": d.get("language"), "split": d["split"]})


def main() -> None:
    b = Builder()
    build(b)
    lens = np.array([len(t) for t in b.toks], np.int64)
    offsets = np.concatenate([[0], np.cumsum(lens)])
    arrays = {"tokens": np.concatenate(b.toks).astype(np.int32), "offsets": offsets,
              "segment": np.concatenate(b.segs), "region": np.concatenate(b.regs),
              "focus": np.concatenate(b.focus).astype(np.uint8),
              "unit": np.full(int(offsets[-1]), -1, np.int16), "subspan": np.zeros(int(offsets[-1]), np.uint8)}
    for i, r in enumerate(b.recs):
        r["index"] = i
        r["offset"] = int(offsets[i])
    commit = subprocess.run(["git", "-C", str(V), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(V), "status", "--porcelain", "--"] + sorted(SOURCES_READ),
                           capture_output=True, text=True).stdout.strip()
    info = CC.save_store("historical", arrays, b.recs, {
        "population": "project-vivisection archived token tapes",
        "source_repo": "malzzz/project-vivisection", "source_commit": commit,
        "source_files_sha256": SOURCES_READ, "source_files_clean_in_git": dirty == "",
        "sealed_refused": SEALED})
    CC.write_json(CC.RESULTS / "historical_corpus_checks.json",
                  {"store": info, "checks": {k: dict(v) for k, v in b.checks.items()}}, script=__file__)
    for k, v in b.checks.items():
        print(k, dict(v))
    print("tokens", int(offsets[-1]), "sequences", len(b.recs))


if __name__ == "__main__":
    main()
