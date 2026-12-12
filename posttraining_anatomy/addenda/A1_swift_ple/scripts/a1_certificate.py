"""Cartography V Addendum A1: certificate, versioned equality ledger, acquisition receipt, resources and additive MRI export.

Reads only A1 results (results/a1_*.json), Cartography V's scope_swift.json (v1 ledger, read only) and Temperance's
conversion contract at a pinned commit (read only, cited). Decision rule: PROTOCOL_ADDENDUM §A1.9.
Outputs:
  SWIFT_PLE_EQUALITY_CERTIFICATE.json                      schema cartography.swift_ple_equality/1
  results/swift_engram_equality_ledger.v2.json             schema cartography.engram_equality_ledger/2
  results/a1_acquisition_receipt.json, results/a1_resources.json
  export/mri_swift_ple_a1_v1/{swift_ple_equality.json, manifest.json}   schema mri.posttraining_anatomy.addendum_a1/1
"""
from __future__ import annotations

import datetime as _dt
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a1_common as C  # noqa: E402

P, W = C.P, C.W
CERT = C.A1 / "SWIFT_PLE_EQUALITY_CERTIFICATE.json"
LEDGER_V2 = "swift_engram_equality_ledger.v2.json"
TEMPERANCE = P.CARTO.parent / "project-temperance"
TEMPERANCE_CONTRACT = "engineering/checkpoint_qualification/configs/conversion_contract.json"
MRI_OUT = C.A1 / "export" / "mri_swift_ple_a1_v1"
MRI_SCHEMA = "mri.posttraining_anatomy.addendum_a1/1"
CV_BASE_COMMIT = "0483908"
HOME = str(Path.home())


def rel(p: Path) -> str:
    return str(p.relative_to(P.CARTO))


def ev(p: Path) -> dict:
    return {"path": rel(p), "sha256": W.sha256_file(p), "bytes": p.stat().st_size}


def git(repo: Path, *args) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout.strip()


def temperance_contract() -> dict:
    """Read-only citation of Gemini's conversion contract at the local engineering-qualification head (no fetch, no write)."""
    head = git(TEMPERANCE, "rev-parse", "engineering-qualification")
    raw = git(TEMPERANCE, "show", f"{head}:{TEMPERANCE_CONTRACT}")
    c = json.loads(raw)
    return {"repository": "malzzz/project-temperance", "branch": "engineering-qualification", "commit": head,
            "path": TEMPERANCE_CONTRACT, "schema": c.get("schema"), "pinned_runtime": c["pinned_runtime"],
            "engram_policy": c["engram_policy"], "mtp_policy": c["mtp_policy"]}


def classify(proven: int, compared: int, unresolved: int, differ: int) -> str:
    if differ:
        return "full_different" if unresolved == 0 else "sampled_different"
    if unresolved == 0:
        return "crypto_identical" if compared == 0 else "full_identical"
    return "sampled_identical" if proven + compared else "not_inspected"


def build() -> dict:
    pf, plan = C.read("a1_preflight.json"), C.read("a1_residual_plan.json")
    wf, acq = C.read("a1_whole_file_test.json"), C.read("a1_acquisition.json")
    cmp_, ctx = C.read("a1_exhaustive_comparison.json"), C.read("a1_engram_context.json")
    lay = {r["name"]: r for r in pf["V6_layout"]}
    cmp_by = {r["part"]: r for r in cmp_["parts"]}
    v1 = {r["name"]: r for r in json.loads((P.RESULTS / "scope_swift.json").read_text())["tensors"]}

    parts = []
    for prow in plan["parts"]:
        i, name = prow["part"], prow["name"]
        L = lay[name]
        base = {"part": i, "canonical_name": name, "dtype": L["dtype"], "shape": L["shape"], "bytes": L["bytes"],
                "logical_rows": [i * C.PART_ROWS, (i + 1) * C.PART_ROWS], "logical_cols": [0, C.PART_COLS],
                "gguf_target": {"tensor": "per_layer_token_embd.weight", "rows": [i * C.PART_ROWS, (i + 1) * C.PART_ROWS]},
                "swift": {"file": L["swift_file"], "byte_range": [L["swift_start"], L["swift_start"] + L["bytes"]]},
                "stock": {"file": L["stock_file"], "byte_range": [L["stock_start"], L["stock_start"] + L["bytes"]]},
                "stock_payload_sha256": pf["stock_tensor_payload_sha256"][name]}
        if i < 120:
            base.update({"evidence": ["lfs_sha256_whole_file"], "proven_bytes": L["bytes"], "compared_bytes": 0,
                         "compared_bytes_cartography_v": 0, "compared_bytes_a1": 0, "unresolved_bytes": 0, "differing_bytes": 0,
                         "swift_payload_sha256": base["stock_payload_sha256"],
                         "swift_payload_sha256_basis": "implied_by_lfs_whole_file_identity (Swift file LFS SHA-256 = stock file "
                                                       "LFS SHA-256 at the pinned revisions; identical header bytes, identical offsets)"})
        else:
            c = cmp_by[i]
            src = c["bytes_by_source"]
            proven = src["xet"]
            compared = src["a1"] + src["cv"]
            base.update({"evidence": [e for e, n in (("xet_chunk_identity", proven), ("direct_comparison_cartography_v_cache", src["cv"]),
                                                       ("direct_comparison_a1", src["a1"])) if n],
                         "proven_bytes": proven, "compared_bytes": compared, "compared_bytes_cartography_v": src["cv"],
                         "compared_bytes_a1": src["a1"], "unresolved_bytes": c["unresolved_bytes"], "differing_bytes": c["differing_bytes"],
                         "swift_payload_sha256": c["swift_payload_sha256"], "swift_payload_sha256_basis": c["swift_payload_sha256_basis"]})
            if c.get("difference"):
                base["difference"] = c["difference"]
        base["payload_sha256_equal"] = base["swift_payload_sha256"] == base["stock_payload_sha256"]
        base["equality_class"] = classify(base["proven_bytes"], base["compared_bytes"], base["unresolved_bytes"], base["differing_bytes"])
        base["cartography_v_class"] = v1[name]["class"]
        parts.append(base)

    total = sum(p["bytes"] for p in parts)
    proven = sum(p["proven_bytes"] for p in parts)
    compared = sum(p["compared_bytes"] for p in parts)
    unresolved = sum(p["unresolved_bytes"] for p in parts)
    differing = [p for p in parts if p["differing_bytes"]]
    complete = unresolved == 0 and all(p["proven_bytes"] + p["compared_bytes"] == p["bytes"] for p in parts)
    contradiction = (not wf["match"]) != bool(differing)           # whole-file test vs exhaustive comparison disagree
    meta_ok = ctx["all_identical"]
    if differing:
        disp = "FAIL"
    elif complete and pf["all_passed"] and not contradiction and all(p["payload_sha256_equal"] for p in parts):
        disp = "PASS"
    else:
        disp = "INCOMPLETE"
    compat = disp == "PASS" and meta_ok

    rows = [r for r in C.a1_rows()]
    by_kind: dict = {}
    for r in rows:
        k = by_kind.setdefault(r["kind"], {"requests": 0, "bytes": 0})
        k["requests"] += 1
        k["bytes"] += r["bytes"]
    a1_pay, cv_pay = C.a1_payload_bytes(), C.cv_payload_bytes()
    accounting = {
        "incremental_a1": {"allowance_bytes": C.ALLOWANCE_BYTES, "payload_bytes": a1_pay, "payload_gib": a1_pay / 2**30,
                           "fraction_of_allowance": a1_pay / C.ALLOWANCE_BYTES, "by_kind": by_kind,
                           "residual_planned_bytes": plan["residual_bytes_total"], "windows": plan["n_windows"],
                           "all_payload_responses_exact_206": acq["all_206_exact"],
                           "ledger": "posttraining_anatomy/external/a1/fetch_log.jsonl (git-ignored; copied into results/a1_acquisition_receipt.json)"},
        "cartography_v_original": {"allowance_bytes": C.CV_ALLOWANCE_BYTES, "payload_bytes": cv_pay,
                                   "ledger": "posttraining_anatomy/external/fetch_log.jsonl (unchanged by A1)"},
        "cumulative": {"allowance_bytes": C.CV_ALLOWANCE_BYTES + C.ALLOWANCE_BYTES, "payload_bytes": cv_pay + a1_pay,
                       "payload_gib": (cv_pay + a1_pay) / 2**30,
                       "fraction_of_cumulative_allowance": (cv_pay + a1_pay) / (C.CV_ALLOWANCE_BYTES + C.ALLOWANCE_BYTES)}}

    ledger_v2 = {"schema": "cartography.engram_equality_ledger/2", "subject": "swift", "supersedes_for_engram": {
        "v1": "posttraining_anatomy/results/scope_swift.json (Cartography V; unchanged)", "v1_sha256": W.sha256_file(P.RESULTS / "scope_swift.json")},
        "rows": []}
    for p in parts:
        r1 = v1[p["canonical_name"]]
        ledger_v2["rows"].append({"name": p["canonical_name"], "component": "engram_table", "bytes": p["bytes"],
                                  "v1": {k: r1.get(k) for k in ("class", "known_fraction", "proven_bytes", "fetched_bytes", "unknown_bytes", "differ")},
                                  "v2": {"class": p["equality_class"], "proven_bytes": p["proven_bytes"], "compared_bytes": p["compared_bytes"],
                                         "compared_bytes_a1": p["compared_bytes_a1"], "unresolved_bytes": p["unresolved_bytes"],
                                         "differing_bytes": p["differing_bytes"], "evidence": p["evidence"]},
                                  "changed_in_v2": r1["class"] != p["equality_class"]})
    for t in ctx["tensors"]:
        r1 = v1[t["name"]]
        cls = "full_identical" if t["byte_identical"] else "full_different"
        ledger_v2["rows"].append({"name": t["name"], "component": r1["component"], "bytes": t["bytes"],
                                  "v1": {k: r1.get(k) for k in ("class", "known_fraction", "proven_bytes", "fetched_bytes", "unknown_bytes", "differ")},
                                  "v2": {"class": cls, "proven_bytes": 0, "compared_bytes": t["bytes"], "compared_bytes_a1": 0,
                                         "unresolved_bytes": 0, "differing_bytes": 0 if t["byte_identical"] else None,
                                         "evidence": ["direct_comparison_cartography_v_cache (re-verified A1)"]},
                                  "changed_in_v2": r1["class"] != cls})
    ledger_v2["summary"] = {"rows": len(ledger_v2["rows"]),
                            "v2_classes": {c: sum(1 for r in ledger_v2["rows"] if r["v2"]["class"] == c) for c in
                                           sorted({r["v2"]["class"] for r in ledger_v2["rows"]})},
                            "rows_changed_from_v1": sum(r["changed_in_v2"] for r in ledger_v2["rows"])}
    C.write_json(LEDGER_V2, ledger_v2, __file__)

    receipt = {"schema": "cartography.acquisition_receipt/1", "allowance": "A1", "accounting": accounting,
               "pinned": {"repo": P.REPOS["swift"][0], "revision": P.REPOS["swift"][1]},
               "rules": "exact HTTP 206; Content-Range = bytes a-b/<registered size>; Content-Length = b-a+1; no whole-file payload GET",
               "rows": rows}
    C.write_json("a1_acquisition_receipt.json", receipt, __file__)

    res_rows = [json.loads(x) for x in (C.RESULTS / "resources_A1.jsonl").read_text().splitlines() if x.strip()]
    step_prov = {}
    for f in ("a1_preflight.json", "a1_residual_plan.json", "a1_whole_file_test.json", "a1_acquisition.json",
              "a1_exhaustive_comparison.json", "a1_engram_context.json"):
        pr = C.read(f)["provenance"]
        step_prov[f] = pr["resources"]
    C.write_json("a1_resources.json", {"per_step": step_prov, "per_write": res_rows,
                                       "wall_seconds_total": sum(v["wall_seconds"] for v in step_prov.values()),
                                       "cpu_seconds_total": sum(v["cpu_user_seconds"] + v["cpu_system_seconds"] + v.get("cpu_children_user_seconds", 0)
                                                                + v.get("cpu_pool_workers_seconds", 0) for v in step_prov.values()),
                                       "peak_rss_gib_max": max(v["peak_rss_gib"] for v in step_prov.values()),
                                       "acquisition_seconds": acq["seconds"], "gpu_used": False, "subject_model_inference_used": False,
                                       "note": "peak_rss counts memory-mapped read-only stock pages touched (file-backed)"}, __file__)

    evidence = [ev(C.PROTOCOL), ev(C.FREEZE)] + [ev(C.RESULTS / f) for f in (
        "a1_preflight.json", "a1_residual_plan.json", "a1_whole_file_test.json", "a1_acquisition.json",
        "a1_exhaustive_comparison.json", "a1_engram_context.json", LEDGER_V2, "a1_acquisition_receipt.json", "a1_resources.json")] + [
        ev(Path(__file__).resolve()), ev(Path(__file__).resolve().parent / "verify_swift_ple.py"), ev(Path(__file__).resolve().parent / "a1_common.py"),
        ev(Path(__file__).resolve().parent / "a1_crosscheck.sh"), ev(C.A1 / "logs" / "crosscheck.log"),
        ev(P.RESULTS / "identity_map_swift.json"), ev(P.RESULTS / "scope_swift.json"), ev(P.PA / "ARTIFACT_REGISTRY.json")]
    tc = temperance_contract()
    head = ctx["head_organisation"]
    cfgf = ctx["config"]["fields"]
    cert = {
        "schema": "cartography.swift_ple_equality/1",
        "certificate_id": "cartography-v-a1-swift-ple-" + _dt.date.today().isoformat(),
        "issued_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "issuer": {"project": "Project Cartography V — Addendum A1", "repository": "malzzz/project-cartography",
                   "branch": "posttraining-anatomy", "cartography_v_commit": CV_BASE_COMMIT,
                   "addendum_path": "posttraining_anatomy/addenda/A1_swift_ple"},
        "disposition": disp,
        "disposition_rule": "PROTOCOL_ADDENDUM §A1.9: PASS iff all 128 parts have 100% byte coverage by cryptographic identity "
                            "and/or exhaustive comparison, zero differing bytes, pre-flight V1–V8 passed and no contradiction with "
                            "the whole-file LFS test; FAIL iff any verified differing byte; else INCOMPLETE.",
        "subjects": {
            "reference": {"repo": P.REPOS["stock"][0], "revision": P.REPOS["stock"][1], "representation": "HF safetensors BF16",
                          "local_path": str(P.STOCK_LOCAL), "local_shards_rehashed_in_a1": [r["shard"] for r in pf["V3"]],
                          "local_shards_match_pinned_lfs_sha256": all(r["match"] for r in pf["V3"])},
            "derivative": {"repo": P.REPOS["swift"][0], "revision": P.REPOS["swift"][1], "representation": "HF safetensors BF16",
                           "revision_verified": pf["checks"]["V1_revision"], "current_head_at_check": pf["V1"]["swift_current_head"],
                           "newer_revision_exists": pf["V1"]["newer_revision_exists"], "substituted": False}},
        "protocol": {"cartography_v": C.cv_protocol(), "addendum": {"path": "posttraining_anatomy/addenda/A1_swift_ple/PROTOCOL_ADDENDUM.md",
                                                                    **C.addendum_freeze()}},
        "preflight_checks": pf["checks"],
        "table": {"logical_shape": [C.N_PARTS * C.PART_ROWS, C.PART_COLS], "dtype": "BF16", "n_parts": C.N_PARTS,
                  "part_shape": [C.PART_ROWS, C.PART_COLS], "part_bytes": C.PART_BYTES,
                  "part_to_logical_rows": "part i = rows [i*1250028, (i+1)*1250028), all 128 columns",
                  "gguf_correspondence": "per_layer_token_embd.weight (llama.cpp f7c9e791 conversion/qwen4exp.py::_place_ple_shard "
                                         "concatenates shards by index); the only tensor removed by --no-ple",
                  "total_payload_bytes": total, "cryptographically_proven_bytes": proven, "exhaustively_compared_bytes": compared,
                  "exhaustively_compared_bytes_a1": sum(p["compared_bytes_a1"] for p in parts),
                  "exhaustively_compared_bytes_cartography_v": sum(p["compared_bytes_cartography_v"] for p in parts),
                  "residual_unresolved_bytes": unresolved, "differing_bytes": sum(p["differing_bytes"] for p in parts),
                  "complete_coverage": complete,
                  "class_counts": {c: sum(1 for p in parts if p["equality_class"] == c) for c in sorted({p["equality_class"] for p in parts})},
                  "parts_with_differences": [p["part"] for p in differing],
                  "all_payload_sha256_equal": all(p["payload_sha256_equal"] for p in parts)},
        "parts": parts,
        "whole_file_lfs_test": {k: wf[k] for k in ("file", "constructed_bytes", "registered_size", "constructed_sha256",
                                                    "swift_lfs_sha256_registry", "swift_lfs_sha256_now", "match", "construction",
                                                    "swift_payload_bytes_used")},
        "addressing_metadata": {"identical": all(v["swift"] == v["stock"] for v in ctx["addressing"].values()),
                                "values": {k: v["stock"] for k, v in ctx["addressing"].items()},
                                "tensors": [t for t in ctx["tensors"] if t["dtype"] == "I64"]},
        "head_organisation": head,
        "architecture_config": {"config_json_byte_identical": ctx["config"]["whole_file_identical"],
                                "config_json_sha256": ctx["config"]["swift_sha256"], "engram_fields": cfgf},
        "context_tensors": [t for t in ctx["tensors"] if t["dtype"] != "I64"],
        "compatibility_decision": {
            "shared_stock_table_substitution_admissible": compat,
            "decision": ("Gemini may proceed with the separately authorised Swift conversion using --no-ple and the registered common "
                         "stock Engram artifact." if compat else "Substitution of the stock Engram table is NOT authorised."),
            "applies_to": "Swift @ b4be5d49 converted with llama.cpp f7c9e791 convert_hf_to_gguf.py --no-mtp --no-ple, loaded with "
                          "--ple <registered common stock Engram GGUF> at the same precision as the stock and ThinkingCap pairings",
            "basis": "The Swift HF BF16 table equals the stock HF BF16 table byte for byte (all 128 parts), so any deterministic "
                     "conversion of the Swift table yields the conversion of the stock table; the registered common Engram GGUFs are "
                     "conversions of the stock table. Addressing tensors and config are identical, so the converter writes the same "
                     "qwen4exp.ple.* metadata into the Swift --no-ple GGUF as into the stock and ThinkingCap conversions.",
            "not_established": ["identical Engram gating, retrieval use or behaviour (the gate/query inputs come from layers whose "
                                "parameters Swift changed: GDN mixers of layers 0 and 1 are full_different in Cartography V)",
                                "equality of any GGUF artifact to the HF table: the common Engram GGUFs are registered by Temperance "
                                "and were not re-verified here", "equality of any Swift tensor outside the Engram block"],
            "precision_contract": "The common table carries the stock artifact's precision (IQ4_NL in UD-Q4_K_M s2, or Q8_0 s2); it is "
                                  "the same table for stock, ThinkingCap and Swift pairings, never a Swift-specific quantisation.",
            "temperance_contract_cited": tc,
            "consumer_post_conversion_checks": {
                "expected_kv": {"qwen4exp.ple.layers": [i - 1 for i in cfgf["ple_layer_ids"]],
                                "qwen4exp.ple.ngram_size": cfgf["ngram_size"], "qwen4exp.ple.heads_per_ngram": cfgf["heads_per_ngram"],
                                "qwen4exp.ple.conv_kernel": cfgf["ple_conv_kernel_size"],
                                "qwen4exp.ple.layer_multipliers": ctx["addressing"]["layer_multipliers"]["stock"],
                                "qwen4exp.ple.head_offsets": ctx["addressing"]["ngram_heads_offsets"]["stock"],
                                "qwen4exp.ple.head_vocab_sizes": ctx["addressing"]["ngram_heads_vocab_sizes"]["stock"]},
                "instructions": ["the Swift --no-ple GGUF must contain no per_layer_token_embd.weight tensor",
                                 "its qwen4exp.ple.* KV block must equal the ThinkingCap --no-ple GGUF's and the expected_kv values above",
                                 "pair it only with the registered common stock Engram GGUF (SHA-256 as in the Temperance contract)"]}},
        "acquisition": accounting,
        "evidence_files": evidence,
        "exclusions_honoured": ["no routed-expert, MTP or vision payload retrieved", "no general delta analysis", "no BF16 low-rank study",
                                "no full checkpoint download, hybrid checkpoint or GGUF conversion", "Temperance and MRI not modified",
                                "no subject-model inference, no GPU, no training"],
        "evidence_labels": {"table_equality": "[I]+[R]", "head_organisation_ngram_order": "[I] Cartography II",
                            "temperance_contract": "[I] cited, not re-verified"}}
    CERT.write_text(json.dumps(W._clean(cert), indent=1, cls=W._Enc) + "\n")
    print("certificate", disp, "compat", compat, "->", rel(CERT))
    return cert


def mri_export(cert: dict) -> None:
    MRI_OUT.mkdir(parents=True, exist_ok=True)
    data = {"disposition": cert["disposition"], "compatibility": cert["compatibility_decision"]["shared_stock_table_substitution_admissible"],
            "subjects": cert["subjects"], "table": cert["table"],
            "parts": [{k: p[k] for k in ("part", "canonical_name", "logical_rows", "gguf_target", "equality_class", "evidence",
                                          "proven_bytes", "compared_bytes", "unresolved_bytes", "differing_bytes",
                                          "stock_payload_sha256", "swift_payload_sha256", "cartography_v_class")} for p in cert["parts"]],
            "addressing_metadata": cert["addressing_metadata"]["values"], "head_organisation": cert["head_organisation"],
            "whole_file_lfs_test": cert["whole_file_lfs_test"]}
    env = {"schema": MRI_SCHEMA, "section": "swift_engram_table_equality", "atlas_class": "static_checkpoint_parameter",
           "evidence_class": "static_checkpoint_parameter", "evidence_status": "prespecified_descriptive",
           "extends": "mri.posttraining_anatomy/1 section equality_classification (export/posttraining_anatomy_v1, unchanged)",
           "sources": [ev(CERT)] + cert["evidence_files"],
           "caveats": ["Static parameter identity of the HF BF16 Engram table only; not Engram gating, retrieval use or behaviour.",
                       "No subject-model inference was run; no behavioural, semantic or causal claim is made or implied.",
                       "Join keys: HF tensor name; GGUF per_layer_token_embd.weight row range."],
           "data": data}
    p = MRI_OUT / "swift_ple_equality.json"
    p.write_text(json.dumps(env, indent=1, default=float).replace(HOME, "~"))
    man = {"schema": MRI_SCHEMA, "additive_to": "posttraining_anatomy/export/posttraining_anatomy_v1/manifest.json",
           "files": [{"file": p.name, "section": env["section"], "atlas_class": env["atlas_class"], "evidence_class": env["evidence_class"],
                      "evidence_status": env["evidence_status"], "sha256": W.sha256_file(p), "bytes": p.stat().st_size}]}
    (MRI_OUT / "manifest.json").write_text(json.dumps(man, indent=1))
    print("mri export ->", rel(MRI_OUT))


if __name__ == "__main__":
    assert C.addendum_freeze()["frozen_prefix_ok"], "PROTOCOL_ADDENDUM.md frozen prefix changed"
    mri_export(build())
