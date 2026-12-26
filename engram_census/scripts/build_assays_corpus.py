"""Corpus store B: the computational-assays dev realizations (native tokenizer), with spans.

Input (read-only):
  computational-assays/panels/dev/*.items.jsonl                 (git-tracked items)
  computational-assays/runs/realizations/dev/*.realizations.jsonl  (local qualification output;
      27,904 native + 27,904 HF realizations; prompt_ids are the exact native token IDs)

For every native realization the prompt is re-rendered through the package's own
assembler (families.*.assemble_item + channels.wrap) to recover character spans,
and the native token pieces are mapped onto them. Checks, per realization:
  * the joined native pieces reproduce the prompt text byte for byte;
  * sha256(prompt_ids) equals the recorded prompt_sha256;
  * the HF realization of the same (item, language, format, channel) has identical IDs.
Nothing is re-tokenized; the archived prompt_ids are used as they are.

Per-token labels: region (census_common.REGIONS), unit (statement / entry / word index,
-1 none, -2 dict opener, 1000+k update k), subspan (var/const/ref/key/value/word/opener).

Output: data/assays.{npz,records.jsonl.gz,store.json}; results/assays_corpus_checks.json
"""
from __future__ import annotations

import gzip
import hashlib
import json
import re
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import census_common as CC  # noqa: E402
from census_common import R, SUB  # noqa: E402

sys.path.insert(0, str(CC.ASSAYS / "src"))
from compassays.channels import CHAT_PROTOCOLS, wrap  # noqa: E402
from compassays.families import get  # noqa: E402
from compassays.item import Item  # noqa: E402

PANELS = CC.ASSAYS / "panels" / "dev"
REALS = CC.ASSAYS / "runs" / "realizations" / "dev"


def _pieces() -> list[bytes]:
    dec = CC.E._byte_decoder()
    out = []
    for s in CC.E.vocab_pieces():
        out.append(bytes(dec[ch] for ch in s) if all(ch in dec for ch in s) else s.encode())
    return out


PIECES = None


def _ids_sha(ids) -> str:
    return hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()


def char_labels(item: Item, real: dict):
    fam = get(item.family)
    asm = fam.assemble_item(item.program, item.tmpl, real["language"], real["format"])
    prompt = wrap(real["channel"], asm)
    sep = prompt.separator if real["separator_placement"] == "prompt" else ""
    text = prompt.text + sep
    n = len(text)
    reg = np.full(n, R["format_marker"], np.uint8)
    unit = np.full(n, -1, np.int16)
    sub = np.zeros(n, np.uint8)
    ch = real["channel"]
    if ch == "raw":
        d0 = 0
    elif ch == "chat_nothink":
        kinds = ["chat_delimiter", "system_message", "chat_delimiter", "chat_delimiter", None,
                 "chat_delimiter", "chat_delimiter", "empty_think", "empty_think"]
        pos = 0
        for seg, k in zip(prompt.segments, kinds):
            if k is not None:
                reg[pos:pos + len(seg.text)] = R[k]
            pos += len(seg.text)
        d0 = prompt.data_offset
    elif ch == "chat_cue_historical":
        p = CHAT_PROTOCOLS[ch]
        reg[:len(p.CHAT)] = R["chat_delimiter"]
        d0 = len(p.CHAT)
        a = d0 + len(asm.text)
        tail = [("<|im_end|>\n<|im_start|>assistant\n", "chat_delimiter"), ("<think></think>\n", "empty_think"),
                (p.CUE, "answer_cue")]
        assert text[a:] == "".join(t for t, _ in tail) + sep, "unexpected historical-cue tail"
        for t, k in tail:
            reg[a:a + len(t)] = R[k]
            a += len(t)
    else:
        raise ValueError(ch)
    dt = asm.text
    D = slice(d0, d0 + len(dt))
    if asm.fmt == "plain":
        reg[D] = R["sequence_content"]
    if asm.fmt == "chat":
        cut = dt.index("\n\n")
        reg[d0:d0 + cut] = R["instruction"]
        fence = dt.index("```", cut)
        nl = dt.index("\n", fence)
        reg[d0 + fence:d0 + nl + 1] = R["code_fence"]
        assert dt.endswith("\n```")
        reg[d0 + len(dt) - 4:d0 + len(dt)] = R["code_fence"]
    spans = asm.spans
    qspans = [v for k, v in spans.items() if k.startswith("query_")]
    if qspans and asm.fmt != "plain":
        qa = min(a for a, _ in qspans)
        ls = dt.rfind("\n", 0, qa) + 1
        le = dt.find("\n", qa)
        le = len(dt) if le < 0 else le
        reg[d0 + ls:d0 + le] = R["query_expression"]
        line = dt[ls:le]
        if line.startswith(">>> "):
            reg[d0 + ls:d0 + ls + 4] = R["format_marker"]
        for stem in ("  # ->", " // ->"):
            if line.endswith(stem):
                reg[d0 + le - len(stem):d0 + le] = R["format_marker"]
    for name, (a, b) in spans.items():
        a += d0
        b += d0
        if name == "header":
            reg[a:b] = R["header_comment"]
        elif re.fullmatch(r"[se]\d+", name):
            reg[a:b] = R["program_statement"]
            unit[a:b] = int(name[1:])
        elif re.fullmatch(r"u\d+", name):
            reg[a:b] = R["program_statement"]
            unit[a:b] = 1000 + int(name[1:])
        elif name == "dict_open":
            reg[a:b] = R["program_statement"]
            unit[a:b] = -2
        elif re.fullmatch(r"w\d+", name):
            unit[a:b] = int(name[1:])
            sub[a:b] = SUB["word"]
        elif re.fullmatch(r"o\d+", name):
            unit[a:b] = int(name[1:])
            sub[a:b] = SUB["opener"]
    for name, (a, b) in spans.items():       # sub-spans after their parents
        a += d0
        b += d0
        m = re.fullmatch(r"[seu]\d+\.(var|c|r\d+|key|value)", name)
        if m:
            k = m.group(1)
            sub[a:b] = SUB["const" if k == "c" else "ref" if k.startswith("r") else k]
    if asm.fmt == "doctest":
        for mm in re.finditer(r"(^|\n)(>>> |\.\.\. )", dt):
            s0 = d0 + mm.start(2)
            reg[s0:s0 + 4] = R["format_marker"]
    nl = d0 + np.flatnonzero(np.frombuffer(dt.encode(), np.uint8) == 10)
    keep = np.isin(reg[nl], list(CC.CHANNEL_SCAFFOLD) + [R["code_fence"]])
    reg[nl[~keep]] = R["layout"]
    if sep:
        reg[len(prompt.text):] = R["layout"]
    return text, reg, unit, sub, asm


def token_labels(ids, text, reg, unit, sub):
    pieces = [PIECES[t] for t in ids]
    joined = b"".join(pieces)
    ok = joined == text.encode()
    n = len(ids)
    treg = np.empty(n, np.uint8)
    tunit = np.empty(n, np.int16)
    tsub = np.empty(n, np.uint8)
    pos = 0
    for i, p in enumerate(pieces):
        s, e = pos, pos + len(p)
        pos = e
        seg = text[s:e]
        j = next((s + k for k, c in enumerate(seg) if not c.isspace()), None)
        if j is None:
            r0 = reg[s] if s < len(reg) else R["layout"]
            treg[i] = r0 if r0 in CC.CHANNEL_SCAFFOLD else R["layout"]
            tunit[i] = unit[s] if s < len(unit) else -1
            tsub[i] = 0
        else:
            treg[i], tunit[i], tsub[i] = reg[j], unit[j], sub[j]
    return ok, treg, tunit, tsub


def item_summary(it: Item) -> dict:
    d, pr = it.dependency, it.pair
    s = {"pair_id": pr["pair_id"], "partner_id": pr["partner_id"], "pair_role": pr["role"], "axis": pr.get("axis"),
         "edit": pr.get("edit"), "roles": pr.get("roles"), "cell": pr.get("cell"), "level": it.params.get("level"),
         "panel": it.panel, "family": it.family, "answer": it.answer["value_key"]}
    if it.family == "list_state":
        s["dep"] = {"query_relevant": d["query_relevant"], "query_irrelevant": d["query_irrelevant"],
                    "copy_style": it.program.get("copy_style"), "query_kind": it.program["query"]["kind"],
                    "variants": pr.get("variants"),
                    "ops": [st["op"] for st in it.program["statements"]]}
    elif it.family == "variable_tracing":
        s["dep"] = {"query_ancestors": d["query_ancestors"], "query_independent": d["query_independent"],
                    "chain": pr["roles"]["chain"],
                    "edit_descendants": next((x["descendants"] for x in d["downstream"]
                                              if pr.get("edit") and x["stmt"] == pr["edit"].get("stmt")), None)}
    elif it.family == "kv_lookup":
        s["dep"] = {"effective": d["effective"], "stale": d["stale"], "similar": d["similar"],
                    "query_key": d["query_key"], "n_entries": d["n_entries"], "n_updates": d["n_updates"]}
    elif it.family == "induction":
        s["dep"] = {"cue_word_positions": d["cue_word_positions"],
                    "answer_first_occurrence": d["answer_first_occurrence"]}
    elif it.family == "bracket_closure":
        s["dep"] = {"answer_opener": d["answer_opener"], "open_depth": d["open_depth"]}
    return s


def process(panel: str) -> dict:
    global PIECES
    if PIECES is None:
        PIECES = _pieces()
    items = {}
    with open(PANELS / f"{panel}.items.jsonl") as f:
        for line in f:
            d = json.loads(line)
            items[d["item_id"]] = Item.from_json(d)
    hf, native = {}, []
    with open(REALS / f"{panel}.realizations.jsonl") as f:
        for line in f:
            r = json.loads(line)
            key = (r["item_id"], r["language"], r["format"], r["channel"])
            if r["tokenizer"].startswith("native:"):
                native.append(r)
            else:
                hf[key] = r["prompt_sha256"]
    toks, regs, units, subs, recs = [], [], [], [], []
    chk = Counter()
    for r in native:
        it = items[r["item_id"]]
        ids = r["prompt_ids"]
        chk["sha_ok"] += _ids_sha(ids) == r["prompt_sha256"]
        key = (r["item_id"], r["language"], r["format"], r["channel"])
        chk["hf_equal"] += hf.get(key) == r["prompt_sha256"]
        text, reg, unit, sub, asm = char_labels(it, r)
        ok, treg, tunit, tsub = token_labels(ids, text, reg, unit, sub)
        chk["roundtrip_ok"] += ok
        chk["n"] += 1
        toks.append(np.asarray(ids, np.int32))
        regs.append(treg)
        units.append(tunit)
        subs.append(tsub)
        cands = {k: v["ids"] for k, v in r["candidates"].items()}
        rec = {"seq_id": r["realization_id"], "item_id": r["item_id"], "language": r["language"],
               "format": r["format"], "channel": r["channel"], "n": len(ids), "answer_pos": len(ids) - 1,
               "correct": r["correct"], "candidates": cands, "scoring": r["scoring"],
               "qsa_regime": r["qsa"]["regime"], "query_rank": r["qsa"]["query_rank"],
               "issues": r["issues"], "origin_id": items[r["item_id"]].pair["pair_id"],
               "program_id": r["item_id"], "population": "assays", "split": r["split"],
               "role_spans": {k: [v["first"], v["last"]] for k, v in r["qsa"]["spans"].items()},
               **item_summary(it)}
        recs.append(rec)
    return {"panel": panel, "tokens": toks, "region": regs, "unit": units, "sub": subs, "records": recs,
            "checks": dict(chk), "n_items": len(items),
            "items_sha256": CC.C.sha256_file(PANELS / f"{panel}.items.jsonl"),
            "realizations_sha256": CC.C.sha256_file(REALS / f"{panel}.realizations.jsonl")}


def main() -> None:
    panels = sorted(p.name.removesuffix(".items.jsonl") for p in PANELS.glob("*.items.jsonl"))
    with ProcessPoolExecutor(len(panels)) as ex:
        outs = list(ex.map(process, panels))
    toks = [t for o in outs for t in o["tokens"]]
    lens = np.array([len(t) for t in toks], np.int64)
    offsets = np.concatenate([[0], np.cumsum(lens)])
    arrays = {"tokens": np.concatenate(toks).astype(np.int32), "offsets": offsets,
              "region": np.concatenate([x for o in outs for x in o["region"]]),
              "unit": np.concatenate([x for o in outs for x in o["unit"]]),
              "subspan": np.concatenate([x for o in outs for x in o["sub"]]),
              "segment": np.zeros(int(offsets[-1]), np.uint8)}
    recs = [r for o in outs for r in o["records"]]
    for i, r in enumerate(recs):
        r["index"] = i
        r["offset"] = int(offsets[i])
    checks = {o["panel"]: {**o["checks"], "n_items": o["n_items"]} for o in outs}
    tot = Counter()
    for c in checks.values():
        tot.update({k: v for k, v in c.items()})
    src = {o["panel"]: {"items_sha256": o["items_sha256"], "realizations_sha256": o["realizations_sha256"]} for o in outs}
    import subprocess
    commit = subprocess.run(["git", "-C", str(CC.ASSAYS), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    info = CC.save_store("assays", arrays, recs, {
        "population": "computational-assays dev panels",
        "source_repo": "Alchemical-Rabbit/computational-assays", "source_commit": commit,
        "tokenizer": "native llama.cpp vocab (realizations' prompt_ids, unchanged)",
        "panels": src})
    CC.write_json(CC.RESULTS / "assays_corpus_checks.json", {"store": info, "per_panel": checks, "total": dict(tot),
                  "all_ok": tot["sha_ok"] == tot["n"] == tot["roundtrip_ok"] == tot["hf_equal"]}, script=__file__)
    print(json.dumps(dict(tot)), "tokens", int(offsets[-1]))


if __name__ == "__main__":
    main()
