"""Step 2: static and rendered analysis of the DavidAU chat template; token tapes vs the official encoder.

Templates are treated as untrusted data. They are
  * parsed (AST only, nothing rendered) to list the context variables they read; and
  * rendered for a fixed set of neutral scenarios by the runtime's own Jinja engine
    (``test-chat-template --no-common``, llama.cpp f7c9e791, no weights loaded), with a
    byte-for-byte cross-check by Jinja2's ImmutableSandboxedEnvironment
    (``render_sandboxed.py``). Each render is a separate process under prlimit
    (4 GiB address space, 60 s CPU) and a wall-clock timeout.

Token tapes:
  official  the official encoder (/data/qwen4-reference/stock/encoding_qwen4.py): segment-wise,
            control segments with special-token parsing, data segments without;
  template  the rendered string tokenized as one string with special parsing, as llama-server does.
Tokenization uses the runtime's llama-tokenize on the stock GGUF vocab (vocab only; the
vocabulary and merges are byte-identical in the DavidAU files, see headers.json).

Outputs: results/template_static.json, results/template_modes.json, results/token_tapes.json.
Full renders go to external/renders/ (git-ignored: they reproduce third-party text).
"""
from __future__ import annotations

import collections
import difflib
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import xc_common as X  # noqa: E402
import census_common as CC  # noqa: E402  (vectorised native Engram addressing, Cartography II)
import engram as E  # noqa: E402

BIN = X.C.LLAMA_CPP / "build/bin"
# an interpreter with jinja2 (the project venv has none); always run with -I
PY_SANDBOX = Path(os.environ.get("XC_SANDBOX_PYTHON", str(Path.home() / "miniconda3/bin/python3")))
TDIR = X.EXT / "templates"
RDIR = X.EXT / "renders"
SCRATCH = X.EXT / "render_ctx"
OFFICIAL_ENCODER = Path("/data/qwen4-reference/stock/encoding_qwen4.py")
TEMPLATES = {"davidau": TDIR / "davidau_q4km.jinja", "stock": TDIR / "stock_main.jinja",
             "official": TDIR / "official_compat.jinja"}
LIMIT = ["prlimit", "--as=4294967296", "--cpu=60"]

# ---------------------------------------------------------------- neutral scenario material
P1 = ("Three boxes are labelled A, B and C. A coin starts in box A. Move the coin from A to C. "
      "Then swap the contents of boxes C and B. Which box holds the coin? Answer with a single letter.")
P2 = "Now move the coin from that box to box A. Which box holds the coin? Answer with a single letter."
R1 = "The coin goes from A to C. Swapping C and B moves it to B."
A1 = "B"
SYS = "You are a careful assistant."
TOOLS = [{"type": "function", "function": {
    "name": "lookup_box", "description": "Return the contents of one box.",
    "parameters": {"type": "object", "properties": {"box": {"type": "string"}}, "required": ["box"]}}}]
NEUTRAL_MODES = ["omni", "deeptree", "hyper", "socrates", "logic", "einstein", "ultra"]
TAG = "{REASON:%s}"


def u(c): return {"role": "user", "content": c}
def s(c): return {"role": "system", "content": c}
def a(c, r=None):
    m = {"role": "assistant", "content": c}
    if r is not None:
        m["reasoning_content"] = r
    return m


def scenarios() -> list[dict]:
    """id, class, template messages/kwargs, and the official-encoder reference for the intended input."""
    out = []

    def add(sid, cls, msgs, kw=None, tools=None, ref_msgs=None, ref_kw=None, note=""):
        out.append({"id": sid, "class": cls, "messages": msgs, "kwargs": kw or {}, "tools": tools,
                    "ref_messages": ref_msgs if ref_msgs is not None else msgs,
                    "ref_kwargs": ref_kw if ref_kw is not None else (kw or {}), "note": note})

    # ordinary use: no tags, no template-specific kwargs
    add("ordinary_user", "ordinary", [u(P1)])
    add("ordinary_user_enable_thinking_true", "ordinary", [u(P1)], {"enable_thinking": True},
        note="llama-server passes enable_thinking=true by default")
    add("ordinary_system_user", "ordinary", [s(SYS), u(P1)])
    add("ordinary_multiturn", "ordinary", [u(P1), a(A1, R1), u(P2)])
    add("ordinary_tools", "ordinary", [u(P1)], tools=TOOLS)
    for eff in ("low", "xhigh", "off"):
        add(f"ordinary_effort_{eff}", "ordinary", [u(P1)], {"reasoning_effort": eff})
    add("ordinary_thinking_false", "ordinary", [u(P1)], {"enable_thinking": False})
    # ordinary text that the template intercepts
    add("trigger_help_word", "edge", [u("help")],
        ref_msgs=[u("Show me the detailed help menu.")],
        note="exact user text 'help'/'menu'/... is rewritten and the help prompt injected")
    add("trigger_incidental_tag_i", "edge", [u(P1 + "\n\nLog excerpt: {REASON:invalid}")],
        ref_kw={"reasoning_effort": "off"},
        note="'{REASON:i' anywhere in a user message forces thinking off even for an unknown mode")
    add("trigger_incidental_tag_x", "edge", [u(P1 + "\n\nLog excerpt: {REASON:xyz}")],
        ref_kw={"reasoning_effort": "xhigh"},
        note="'{REASON:x' anywhere in a user message forces xhigh even for an unknown mode")
    add("trigger_documented_xhigh_tag", "edge", [u(TAG % "xhigh" + " " + P1)], ref_msgs=[u(P1)],
        ref_kw={"reasoning_effort": "xhigh"},
        note="the help text documents {REASON:xhigh}; reference = the intended xhigh effort")
    add("trigger_documented_007_tag", "edge", [u(TAG % "007" + " " + P1)], ref_msgs=[u(P1)],
        note="mode '007' collides with the '0' (low) prefix; reference = the intended default-effort input")
    add("api_default_effort_override", "mode", [u(P1)], {"default_effort_override": "deeptree"},
        ref_kw={}, note="template kwarg selects a mode without any tag in the messages")
    # selected neutral computational reasoning modes, via the documented in-message tag
    for m in NEUTRAL_MODES:
        add(f"mode_{m}", "mode", [u(TAG % m + " " + P1)], ref_msgs=[u(P1)])
    for pre, eff in (("x", "xhigh"), ("0", "low"), ("i", "off")):
        for m in ("deeptree", "logic"):
            add(f"mode_{pre}{m}", "mode", [u(TAG % (pre + m) + " " + P1)], ref_msgs=[u(P1)],
                ref_kw={"reasoning_effort": eff})
    add("mode_deeptree_system_user", "mode", [s(SYS), u(TAG % "deeptree" + " " + P1)], ref_msgs=[s(SYS), u(P1)])
    add("mode_deeptree_multiturn", "mode", [u(TAG % "deeptree" + " " + P1), a(A1, R1), u(P2)],
        ref_msgs=[u(P1), a(A1, R1), u(P2)])
    add("mode_logic_tools_multiturn", "mode",
        [u(TAG % "logic" + " " + P1), {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "lookup_box", "arguments": {"box": "B"}}}]},
         {"role": "tool", "tool_call_id": "c1", "content": "coin"}],
        tools=TOOLS,
        ref_msgs=[u(P1), {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "lookup_box", "arguments": {"box": "B"}}}]},
                  {"role": "tool", "tool_call_id": "c1", "content": "coin"}])
    return out


# ---------------------------------------------------------------- rendering
def _ctx(sc: dict, which: str) -> dict:
    ctx = {"messages": sc["messages"], "add_generation_prompt": True, "bos_token": "", "eos_token": "<|im_end|>"}
    if sc["tools"]:
        ctx["tools"] = sc["tools"]
    ctx.update(sc["kwargs"])
    return ctx


def render(template: Path, ctx: dict, engine: str) -> tuple[str | None, str]:
    SCRATCH.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256((str(template) + json.dumps(ctx, sort_keys=True) + engine).encode()).hexdigest()[:16]
    cp, op = SCRATCH / f"{h}.json", SCRATCH / f"{h}.{engine}.out"
    cp.write_text(json.dumps(ctx))
    if op.exists():
        op.unlink()
    if engine == "llama.cpp":
        cmd = LIMIT + [str(BIN / "test-chat-template"), str(template), "--no-common", "--json", str(cp),
                       "--output", str(op)]
    else:
        cmd = LIMIT + [str(PY_SANDBOX), "-I", str(HERE / "render_sandboxed.py"), str(template), str(cp), str(op)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=120, cwd=SCRATCH,
                       env={"PATH": "/usr/bin:/bin", "CUDA_VISIBLE_DEVICES": ""})
    if r.returncode != 0 or not op.exists():
        err = (r.stderr or r.stdout)[-400:]
        return None, err
    return op.read_text(encoding="utf-8"), ""


# ---------------------------------------------------------------- tokenizer + official encoder
class LlamaTok:
    """TokenizerProtocol for the official encoder, backed by the runtime's llama-tokenize (vocab only)."""

    def __init__(self):
        self.calls = 0

    @lru_cache(maxsize=None)
    def tokenize_segment(self, text: str, allow_special: bool = False) -> tuple:
        if not text:
            return ()
        cmd = [str(BIN / "llama-tokenize"), "-m", str(X.STOCK_MAIN), "--stdin", "--ids", "--log-disable",
               "--no-escape"]
        if not allow_special:
            cmd.append("--no-parse-special")
        self.calls += 1
        r = subprocess.run(cmd, input=text.encode("utf-8"), capture_output=True, check=True,
                           env={"CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/bin:/bin"})
        line = [l for l in r.stdout.decode().strip().splitlines() if l.startswith("[")][-1]
        ids = tuple(int(x) for x in line.strip("[]").split(",") if x.strip())
        if E.text_of(ids) != text:
            raise AssertionError("tokenizer round trip failed")
        return ids

    def decode(self, ids, **kw) -> str:
        return E.text_of([ids] if isinstance(ids, int) else ids)


@lru_cache(maxsize=None)
def official_encoder():
    spec = importlib.util.spec_from_file_location("encoding_qwen4", OFFICIAL_ENCODER)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(spec.name, None)
    return mod


def official_tape(tok: LlamaTok, msgs, tools, kw) -> tuple[str, list[int]]:
    enc = official_encoder().Qwen4ChatEncoder(tok)
    k = {kk: v for kk, v in kw.items() if kk in ("enable_thinking", "reasoning_effort", "preserve_thinking")}
    segs = enc.encode(msgs, tools, add_generation_prompt=True, **k)
    ids = []
    for sg in segs:
        ids.extend(tok.tokenize_segment(sg.text, allow_special=sg.allow_special))
    return "".join(sg.text for sg in segs), ids


# ---------------------------------------------------------------- tape comparison
SPECIAL_MIN = 248044
IM_START, IM_END, THINK_O, THINK_C = 248045, 248046, 248068, 248069


def turns(ids: list[int], tok: LlamaTok) -> list[dict]:
    """Split a tape at <|im_start|>; role = decoded text up to the first newline."""
    out, cur = [], None
    for i, t in enumerate(ids):
        if t == IM_START:
            if cur:
                out.append(cur)
            cur = {"start": i, "ids": [t]}
        elif cur is not None:
            cur["ids"].append(t)
    if cur:
        out.append(cur)
    for c in out:
        body = tok.decode(c["ids"][1:])
        c["role"] = body.split("\n", 1)[0]
        c["n"] = len(c["ids"])
        c["has_think"] = THINK_O in c["ids"]
    return out


def tape_diff(ref: list[int], got: list[int], tok: LlamaTok) -> dict:
    sm = difflib.SequenceMatcher(None, ref, got, autojunk=False)
    ops = []
    ins_tokens = 0
    inserted_positions = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        txt = tok.decode(got[j1:j2])
        ops.append({"op": tag, "ref_span": [i1, i2], "got_span": [j1, j2], "ref_len": i2 - i1, "got_len": j2 - j1,
                    "got_special_tokens": sum(1 for t in got[j1:j2] if t >= SPECIAL_MIN),
                    "got_text_head": txt[:120], "got_text_sha256": X.sha(txt),
                    "ref_text": tok.decode(ref[i1:i2])[:200]})
        ins_tokens += (j2 - j1) - (i2 - i1)
        inserted_positions.extend(range(j1, j2))
    first = next((i for i, (x, y) in enumerate(zip(ref, got)) if x != y), None)
    if first is None and len(ref) != len(got):
        first = min(len(ref), len(got))
    return {"identical": ref == got, "ref_len": len(ref), "got_len": len(got), "net_added_tokens": len(got) - len(ref),
            "first_divergence": first, "ops": ops, "_inserted_positions": inserted_positions}


def engram_rows(ids: list[int]) -> np.ndarray:
    return CC.rows_for_sequences(np.asarray(ids, dtype=np.int64), np.array([0], dtype=np.int64))


# ---------------------------------------------------------------- instruction-text characterisation
FLAGS = {
    "sampler_settings_in_text": r"temperature|top[ _-]?p|top[ _-]?k|rep(etition)?[ _-]?pen",
    "reasoning_channel_directives": r"monologue|internal reasoning|reasoning stream|inside your (reasoning|thinking)|thought process",
    "output_format_directives": r"output format|formatting requirements|headings?|bullet|table|outline hierarchy",
    "verbosity_mandates": r"exhaustive|do not summari[sz]e|do not compress|verbose|extensive|never truncate|in full\b",
    "multi_candidate_generation": r"three \(3\)|20 agents|ideaarray|multiple distinct|competing",
    "self_scoring": r"confidence score|probability that this step",
    "persona_assignment": r"\byou are (a|an|the)\b",
    "short_answer_bypass": r"bypass all directives|if simple|straightforward: ",
    "promotion_links": r"huggingface\.co|buy me a coffee|davidau",
    "special_token_strings": r"<\|[a-z_]+\|>|</?think>|</?tool_call>",
}


def characterise(text: str, tok: LlamaTok) -> dict:
    low = text.lower()
    ids = tok.tokenize_segment(text, allow_special=True)
    ids_data = tok.tokenize_segment(text, allow_special=False)
    title = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")[:120]
    heads = [ln.strip()[:80] for ln in text.splitlines()
             if re.match(r"^\s*(#+ |\*\*[A-Z]|[A-Z][A-Z0-9 &:/()'-]{6,}:?$|PHASE \d|STEP \d|DIMENSION \d)", ln)]
    return {"chars": len(text), "bytes": len(text.encode()), "sha256": X.sha(text),
            "tokens_special_parsed": len(ids), "tokens_as_data": len(ids_data),
            "special_parse_changes_tokens": ids != ids_data,
            "title": title, "n_headings": len(heads), "headings_head": heads[:12],
            "flags": {k: len(re.findall(p, low)) for k, p in FLAGS.items()}}


INJECT_RE = re.compile(r"<\|im_start\|>(user|assistant|system|tool)\n(.*?)\n\n(?:[^<]*?)<\|im_end\|>\n", re.S)


def injected_text(render_out: str, sys_effort_line: str) -> str | None:
    """The instruction block of the first injected turn (text before the blank line)."""
    body = render_out.split(sys_effort_line, 1)[-1]
    m = re.search(r"<\|im_start\|>(?:user|system)\n(.*?)\n\n<\|im_end\|>\n", body, re.S)
    return m.group(1) if m else None


# ---------------------------------------------------------------- main
def main() -> None:
    tok = LlamaTok()
    RDIR.mkdir(parents=True, exist_ok=True)

    # ---- static (parse only)
    static = {}
    for name, p in TEMPLATES.items():
        mp = SCRATCH / f"meta_{name}.json"
        SCRATCH.mkdir(parents=True, exist_ok=True)
        subprocess.run(LIMIT + [str(PY_SANDBOX), "-I", str(HERE / "render_sandboxed.py"), "--meta", str(p), str(mp)],
                       check=True, timeout=120, cwd=SCRATCH, env={"PATH": "/usr/bin:/bin"})
        meta = json.loads(mp.read_text())
        src = p.read_text()
        static[name] = {"sha256": X.sha(src), "bytes": len(src.encode()), "chars": len(src),
                        "lines": src.count("\n") + 1, "undeclared_variables": meta["undeclared_variables"],
                        "n_assignments": len(meta["assignments"]),
                        "n_block_assignments": sum(x["block"] for x in meta["assignments"]),
                        "macros": [m["name"] for m in meta["macros"]], "n_if": meta["n_if"], "n_for": meta["n_for"],
                        "non_ascii_chars": sum(1 for ch in src if ord(ch) > 127)}
    src = TEMPLATES["davidau"].read_text()
    mods = re.search(r"set reason_mods = \[(.*?)\]", src).group(1)
    reason_mods = re.findall(r"'([^']+)'", mods)
    imap_keys = re.findall(r"^\s*'([^']+)':", src.split("set instruction_map = {", 1)[1].split("} %}", 1)[0], re.M)
    official_src = TEMPLATES["official"].read_text()
    tail_start = src.index("{%- macro render_reasoning(reasoning) -%}")
    static["davidau_structure"] = {
        "reason_mods": reason_mods, "n_reason_mods_unique": len(set(reason_mods)),
        "instruction_map_keys": imap_keys,
        "reason_mods_without_instruction": sorted(set(reason_mods) - set(imap_keys)),
        "effort_modes_mapped_to_empty_text": ["off", "low", "xhigh", "high", "medium"],
        "tag_syntax": "{REASON:<mode>} in a user message; prefixes x=xhigh, 0=low, i=off (instruct)",
        "kwargs_read": [v for v in static["davidau"]["undeclared_variables"]
                        if v not in static["official"]["undeclared_variables"]],
        "help_trigger_words": re.findall(r'txt ?== ?"([^"]+)"', src),
        "tamper_check": "l_car changes if the help text lacks '.co/DavidAU'; it gates a kwargs-only branch",
        "official_rendering_tail_offset": tail_start,
        "official_template_tail_identical": None,
    }
    # The rendering tail of the DavidAU template vs the official template (lines after the mode logic).
    off_tail = official_src[official_src.index("{%- macro render_reasoning(reasoning) -%}"):]
    dv_tail = src[tail_start:]
    sm = difflib.SequenceMatcher(None, off_tail.splitlines(), dv_tail.splitlines(), autojunk=False)
    static["davidau_structure"]["official_template_tail_identical"] = off_tail == dv_tail
    static["davidau_structure"]["tail_line_diff"] = [
        {"op": t, "official": off_tail.splitlines()[i1:i2], "davidau": dv_tail.splitlines()[j1:j2]}
        for t, i1, i2, j1, j2 in sm.get_opcodes() if t != "equal"]
    X.write_json("template_static.json", {"templates": static}, __file__)

    # ---- every mode: injected text and its characterisation (llama.cpp engine)
    modes = {}
    effort_line = "Reasoning effort is set to "
    for m in dict.fromkeys(reason_mods):
        sc = {"messages": [u(TAG % m + " " + P1)], "tools": None, "kwargs": {}}
        out, err = render(TEMPLATES["davidau"], _ctx(sc, "davidau"), "llama.cpp")
        if out is None:
            modes[m] = {"render_error": err}
            continue
        sysline = out.split("<|im_end|>", 1)[0]
        txt = injected_text(out, sysline + "<|im_end|>\n")
        entry = {"system_line": sysline.replace("<|im_start|>system\n", ""), "injected": txt is not None,
                 "render_sha256": X.sha(out)}
        if txt:
            entry.update(characterise(txt, tok))
        modes[m] = entry
    X.write_json("template_modes.json", {"probe_message": TAG % "<mode>" + " " + P1, "modes": modes}, __file__)

    # ---- scenario matrix: renders, cross-engine check, tapes
    rows = []
    for sc in scenarios():
        rec = {k: sc[k] for k in ("id", "class", "kwargs", "note")}
        rec["ref_kwargs"] = sc["ref_kwargs"]
        renders = {}
        for name, p in TEMPLATES.items():
            o_cpp, e1 = render(p, _ctx(sc, name), "llama.cpp")
            o_py, e2 = render(p, _ctx(sc, name), "jinja2-sandbox") if name == "davidau" or sc["class"] != "mode" else (None, "skipped")
            renders[name] = o_cpp
            r = {"ok": o_cpp is not None, "error": e1[-300:] if o_cpp is None else ""}
            if o_cpp is not None:
                (RDIR / f"{sc['id']}.{name}.txt").write_text(o_cpp)
                r.update({"chars": len(o_cpp), "sha256": X.sha(o_cpp)})
            if e2 != "skipped":
                r["jinja2_sandbox_identical"] = (o_py == o_cpp) if (o_py is not None and o_cpp is not None) else None
                if o_py is None:
                    r["jinja2_error"] = e2[-300:]
            rec.setdefault("renders", {})[name] = r
        # official encoder: same raw input, and the intended (tag-free) input
        try:
            o_str, o_ids = official_tape(tok, sc["messages"], sc["tools"], sc["kwargs"] if sc["class"] != "mode" else {})
        except Exception as ex:  # e.g. kwargs the official encoder rejects
            o_str, o_ids = None, None
            rec["official_raw_error"] = repr(ex)[:200]
        r_str, r_ids = official_tape(tok, sc["ref_messages"], sc["tools"], sc["ref_kwargs"])
        tapes = {"official_intended": r_ids}
        for name, out in renders.items():
            if out is not None:
                tapes[f"{name}_template"] = list(tok.tokenize_segment(out, allow_special=True))
        rec["string_equal"] = {
            "stock_template==official_encoder(raw)": renders["stock"] == o_str if o_str is not None else None,
            "official_template==official_encoder(raw)": renders["official"] == o_str if o_str is not None else None,
            "davidau_template==official_encoder(intended)": renders["davidau"] == r_str,
        }
        rec["tape_equal"] = {
            "stock_template==official_encoder(raw)": (tapes.get("stock_template") == o_ids) if o_ids else None,
            "davidau_template==official_encoder(intended)": tapes.get("davidau_template") == r_ids,
        }
        d = tape_diff(r_ids, tapes["davidau_template"], tok) if "davidau_template" in tapes else None
        if d:
            ins = d.pop("_inserted_positions")
            dt = tapes["davidau_template"]
            t_ref, t_got = turns(r_ids, tok), turns(dt, tok)
            d["turns_official"] = [(t["role"], t["n"], t["has_think"]) for t in t_ref]
            d["turns_davidau"] = [(t["role"], t["n"], t["has_think"]) for t in t_got]
            d["assistant_turns_without_think_davidau"] = sum(1 for t in t_got if t["role"] == "assistant"
                                                             and not t["has_think"])
            # generation prefix = tokens after the last <|im_start|>
            gp = lambda ids: ids[max(i for i, t in enumerate(ids) if t == IM_START):]
            d["generation_prefix_identical"] = gp(r_ids) == gp(dt)
            d["generation_prefix"] = tok.decode(gp(dt))
            # where the last user content starts (shift in absolute position)
            def last_user_start(ts):
                us = [t for t in ts if t["role"] == "user"]
                return us[-1]["start"] if us else None
            d["last_user_turn_start"] = {"official": last_user_start(t_ref), "davidau": last_user_start(t_got)}
            if ins:
                erows = engram_rows(dt)
                d["engram_rows_addressed_by_added_tokens"] = int(np.unique(erows[ins].reshape(-1)).size)
                d["engram_rows_addressed_by_official_tape"] = int(np.unique(engram_rows(r_ids).reshape(-1)).size)
            rec["davidau_vs_official_intended"] = d
        rec["tape_lengths"] = {k: len(v) for k, v in tapes.items()}
        rows.append(rec)
        print(sc["id"], rec["tape_lengths"], rec["string_equal"], flush=True)

    X.write_json("token_tapes.json", {
        "scenario_material": {"P1": P1, "P2": P2, "R1": R1, "A1": A1, "SYS": SYS, "TOOLS": TOOLS},
        "tokenizer": {"binary": "llama-tokenize (llama.cpp f7c9e791), vocab of the stock GGUF",
                      "round_trip_checked": True, "calls": tok.calls},
        "scenarios": rows}, __file__)


if __name__ == "__main__":
    main()
