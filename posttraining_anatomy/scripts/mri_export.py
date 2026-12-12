"""Versioned machine-readable export for Project MRI: schema mri.posttraining_anatomy/1 (MRI itself is not modified).

Reads only posttraining_anatomy results (no recomputation). Envelope as in mri.weightspace_atlas/1 and
mri.temporal_coadaptation/1:
  {"schema", "section", "atlas_class", "evidence_class", "evidence_status", "sources": [{path, sha256}], "caveats", "data"}
Join keys: HF tensor name (all subjects share names, shapes, dtypes), GGUF tensor name and transform
(TENSOR_CORRESPONDENCE.json), and for GDN heads unit_id qwen4.blk.<L>.gdn.vhead.<GGUF j> with value_head_hf and key_head.
No semantic roles or causal component labels are exported (none were measured).
Outputs: export/posttraining_anatomy_v1/*.json + manifest.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pa_common as P  # noqa: E402

W = P.W
SCHEMA = "mri.posttraining_anatomy/1"
OUT = P.PA / "export" / "posttraining_anatomy_v1"
HOME = str(Path.home())
COMMON = ["Released-checkpoint deltas relative to the pinned stock reference (Qwen/Qwen4-35B-A3B @ c93e56b8); not complete optimisation updates.",
          "Static parameter identity and geometry only: no subject-model inference was run; no behavioural, semantic or causal claim is made or implied.",
          "Publisher training descriptions are treated as claims [A], never as evidence."]


def R(name, base=None):
    p = (base or P.RESULTS) / name
    return json.loads(p.read_text()) if p.exists() else None


def src(*names):
    out = []
    for n in names:
        for p in (P.RESULTS / n, P.PA / n):
            if p.exists():
                out.append({"path": str(p.relative_to(P.CARTO)), "sha256": W.sha256_file(p)})
                break
    return out


def strip(x):
    if isinstance(x, dict):
        return {k: strip(v) for k, v in x.items() if k != "provenance"}
    if isinstance(x, list):
        return [strip(v) for v in x]
    if isinstance(x, str):
        return x.replace(HOME, "~")
    return x


def emit(manifest, section, atlas_class, evidence_class, status, sources, data, caveats=()):
    env = {"schema": SCHEMA, "section": section, "atlas_class": atlas_class, "evidence_class": evidence_class,
           "evidence_status": status, "sources": src(*sources), "caveats": COMMON + list(caveats), "data": strip(data)}
    p = OUT / f"{section}.json"
    p.write_text(json.dumps(env, indent=1, sort_keys=False, default=float))
    manifest.append({"file": p.name, "section": section, "atlas_class": atlas_class, "evidence_class": evidence_class,
                     "evidence_status": status, "sha256": W.sha256_file(p), "bytes": p.stat().st_size})


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    man = []
    reg = R("ARTIFACT_REGISTRY.json", P.PA)
    emit(man, "provenance_subjects", "static_checkpoint_parameter", "static_checkpoint_parameter", "provenance",
         ["ARTIFACT_REGISTRY.json"], {"subjects": {k: {"repo": v[0], "revision": v[1]} for k, v in {**P.REPOS, **P.HIST}.items()},
                                      "registry": reg})
    corr = R("TENSOR_CORRESPONDENCE.json", P.PA)
    emit(man, "tensor_correspondence", "static_checkpoint_parameter", "static_checkpoint_parameter", "provenance",
         ["TENSOR_CORRESPONDENCE.json", "stage_b_verification.json"],
         {"correspondence": corr, "stock_vs_gguf_verification": {k: v for k, v in (R("stage_b_verification.json") or {}).items() if k != "per_tensor"}})
    summ = R("scope_summary.json")
    emit(man, "equality_classification", "static_checkpoint_parameter", "static_checkpoint_parameter", "prespecified_descriptive",
         ["scope_swift.json", "scope_tc.json", "scope_summary.json", "acquisition_plan.json"],
         {"classes": ["crypto_identical", "full_identical", "full_different", "sampled_identical", "sampled_different", "not_inspected",
                      "correspondence_unresolved"],
          "per_tensor": {d: (R(f"scope_{d}.json") or {}).get("tensors") for d in P.DERIVS}, "summary": summ,
          "validation_windows": {d: {k: v for k, v in (R(f"acq_V_{d}.json") or {}).items() if k != "windows"} for d in P.DERIVS}},
         ["Bytes not proven by SHA-256 / Xet chunk identity and not fetched are 'unknown', never 'changed'.",
          "Sampled-identical statements carry their inspected fraction and are not promoted to complete equality."])
    emit(man, "expert_unit_coverage", "static_checkpoint_parameter", "static_checkpoint_parameter", "prespecified_descriptive",
         ["scope_expert_units.json"], R("scope_expert_units.json"))
    emit(man, "delta_atlas", "reconstructed_static_value", "reconstructed_computation", "prespecified_descriptive",
         ["delta_atlas_swift.json", "delta_atlas_tc.json", "concentration_atlas.json", "gdn_head_deltas.json"],
         {"per_tensor": {d: (R(f"delta_atlas_{d}.json") or {}).get("tensors") for d in P.DERIVS},
          "concentration": R("concentration_atlas.json"), "gdn_head_deltas": R("gdn_head_deltas.json")},
         ["Four separate concentration views (parameter count, energy, typical relative displacement, outlier); no combined importance score."])
    emit(man, "update_alignment", "functional_correspondence_test", "descriptive_statistic", "registered_test", ["alignment.json"],
         R("alignment.json"), ["Shared-reference descriptive alignment; not evidence of a shared recipe or of independent convergence."])
    emit(man, "low_rank", "reconstructed_static_value", "reconstructed_computation", "prespecified_descriptive", ["lowrank.json"],
         R("lowrank.json"), ["Geometric compatibility only; no adapter was generated, loaded or executed."])
    emit(man, "gdn_temporal", "functional_correspondence_test", "descriptive_statistic", "registered_test",
         ["gdn_temporal.json", "gdn_temporal_heads.json", "timescale_dependence.json"],
         {"summary": R("gdn_temporal.json"), "heads": (R("gdn_temporal_heads.json") or {}).get("heads"),
          "timescale_dependence": R("timescale_dependence.json")},
         ["Target is the static half-life h0 = ln2 / (exp(A_log) softplus(dt_bias)); not realised or functional memory.",
          "Independent support is layers (30), not heads."])
    sc = {d: (R(f"scope_{d}.json") or {}).get("tensors", []) for d in P.DERIVS}
    emit(man, "engram_routing_hc_identity", "static_checkpoint_parameter", "static_checkpoint_parameter", "prespecified_descriptive",
         ["scope_swift.json", "scope_tc.json"],
         {d: [r for r in rows if r["family"] in ("engram", "moe", "hc") or str(r["component"]).startswith(("engram", "moe", "hc", "mtp:moe", "mtp:hc"))]
          for d, rows in sc.items()},
         ["Parameter identity does not imply unchanged recruitment, routing or utilisation."])
    emit(man, "quantisation_controls", "instrument_qualification", "descriptive_statistic", "prespecified_descriptive",
         ["quant_controls.json"], R("quant_controls.json"))
    res = [json.loads(x) for x in (P.RESULTS / "resources.jsonl").read_text().splitlines()] if (P.RESULTS / "resources.jsonl").exists() else []
    emit(man, "resources", "provenance", "static_checkpoint_parameter", "provenance", ["resources.jsonl"],
         {"per_result": res, "remote_payload_bytes": P.payload_bytes(), "budget_bytes": P.BUDGET_BYTES,
          "ledger_rows": sum(1 for _ in P.LEDGER.open()) if P.LEDGER.exists() else 0})
    emit(man, "unresolved", "proposed_experiment", "proposed_experiment", "unavailable", ["scope_summary.json"],
         R("unresolved.json") or {})
    (OUT / "manifest.json").write_text(json.dumps({"schema": SCHEMA, "files": man}, indent=1))
    print("exported", len(man), "sections to", OUT.relative_to(P.CARTO))


if __name__ == "__main__":
    main()
