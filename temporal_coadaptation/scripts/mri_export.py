"""Versioned machine-readable export for Project MRI: schema mri.temporal_coadaptation/1 (MRI itself is not modified).

Reads only temporal_coadaptation/results/*.json (no recomputation). Envelope, as in Cartography III's
mri.weightspace_atlas/1:
  {"schema", "section", "atlas_class", "evidence_class", "evidence_status", "sources": [{path, sha256}], "caveats", "data"}
evidence_status distinguishes: registered_test | prespecified_descriptive | exploratory | separately_labelled_recalibration |
  instrument_qualification | provenance | proposed_experiment | unavailable.
No functional or semantic labels for recurrent heads are exported (none were measured).
Outputs: export/temporal_coadaptation_v1/*.json + manifest.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tc_common as T  # noqa: E402

W = T.W
SCHEMA = "mri.temporal_coadaptation/1"
OUT = T.TC / "export" / "temporal_coadaptation_v1"
MAP = {"static_checkpoint_parameter": "static_checkpoint_parameter",
       "reconstructed_static_value": "reconstructed_computation",
       "learned_weight_space_embedding": "descriptive_statistic",
       "conventional_numerical_feature": "descriptive_statistic",
       "instrument_qualification": "descriptive_statistic",
       "functional_correspondence_test": "descriptive_statistic",
       "exploratory_geometric_interpretation": "exploratory_interpretation",
       "proposed_experiment": "proposed_experiment"}
HOME = str(Path.home())
COMMON = ["Statistical correspondence only: no causal, semantic-memory or functional-necessity claim is made or implied.",
          "Independent support is layers (Qwen4 30, Qwen3-Next 36) and checkpoints (2), not heads, pairs or tokens.",
          "Target is the static half-life h0 = ln2 / (exp(A_log) softplus(dt_bias)) at alpha = 0, not realised or functional memory."]
THETA = ["Theta-200M posterior-mean latents, mean-pooled per tensor; paired [q,k] / [v,z] windows unless the condition says otherwise.",
         "Theta's training corpus probably contains architectural relatives of both subjects (Qwen3.5-family and a small Qwen3-Next-architecture model), but neither subject."]


def R(name):
    p = T.RESULTS / name
    return json.loads(p.read_text()) if p.exists() else None


def src(*names):
    out = []
    for n in names:
        p = (T.RESULTS / n) if (T.RESULTS / n).exists() else (T.TC / n)
        if p.exists():
            out.append({"path": str(p.relative_to(T.CARTO)), "sha256": W.sha256_file(p)})
    return out


def strip(x):
    if isinstance(x, dict):
        return {k: strip(v) for k, v in x.items() if k != "provenance"}
    if isinstance(x, list):
        return [strip(v) for v in x]
    return x


def emit(files, section, atlas_class, status, sources, data, caveats=()):
    if data is None:
        return
    env = {"schema": SCHEMA, "section": section, "atlas_class": atlas_class, "evidence_class": MAP[atlas_class],
           "evidence_status": status, "sources": sources, "caveats": list(COMMON) + list(caveats), "data": strip(data)}
    p = OUT / f"{section}.json"
    p.write_text(json.dumps(W._clean(env), indent=1).replace(HOME, "~"))
    files.append({"file": p.name, "section": section, "atlas_class": atlas_class, "evidence_class": MAP[atlas_class],
                  "evidence_status": status, "sha256": W.sha256_file(p), "bytes": p.stat().st_size})


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    files = []
    d = R("stage_d_subject.json")
    emit(files, "provenance_subjects", "static_checkpoint_parameter", "provenance", src("stage_d_subject.json", "PROTOCOL.md"),
         {"qwen4": {"model": "Qwen4-35B-A3B", "access": "Cartography III read-only GGUF adapter (BF16 GGUF; stock UD-Q4_K_M; plain requants)",
                    "z_gate": "sigmoid"},
          "qwen3next": d and {k: d[k] for k in ("subject", "config", "checks", "semantics", "tensor_sha256", "bytes_fetched_tensors",
                                                 "native_sources", "lineage_qwen3next_vs_qwen4",
                                                 "lineage_qwen35_35b_a3b_vs_qwen4_diagnostic")}},
         ["Qwen3-Next bytes are pinned HTTP range reads of 4 GDN tensors per layer (1.70 GiB of ~160 GB); no model code fetched or run."])
    a = R("stage_a_roles.json")
    emit(files, "role_encoding", "functional_correspondence_test", "registered_test", src("stage_a_roles.json", "stage_a_reproducibility.json"),
         a and {"conditions": {"P": "paired [q_g,k_g], [v_h,z_h] (Cartography III)", "I": "each role tensor alone (native padding)",
                               "Z": "role tensor + all-zero neighbour (same positions/metadata)",
                               "S": "swapped neighbour within layer", "R": "channel-permuted paired (Stage B5)"},
                "reproducibility": R("stage_a_reproducibility.json"), **a}, THETA)
    b = R("stage_b_pairs_qwen4.json")
    emit(files, "pair_tests_qwen4", "functional_correspondence_test", "registered_test", src("stage_b_pairs_qwen4.json"), b, THETA +
         ["Pairs are the two value heads reading one key head under the native map (Qwen4 GGUF j and j+16)."])
    c = R("stage_c_baselines.json")
    emit(files, "baseline_comparison_qwen4", "functional_correspondence_test", "registered_test", src("stage_c_baselines.json", "scripts/geometry.py"),
         c, THETA + ["aug = Cartography III conventional without near_zero_frac + prespecified geometry (geometry.py); exact zeros are diagnostics only."])
    hc = R("stage_c_heads.json")
    emit(files, "heads_qwen4", "reconstructed_static_value", "prespecified_descriptive", src("stage_c_heads.json"), hc,
         ["heldout_pred_* are held-layer out-of-fold predictions (layer mod 5)."])
    e = R("stage_e_replication.json")
    emit(files, "replication_qwen3next", "functional_correspondence_test", "registered_test", src("stage_e_replication.json"), e, THETA)
    he, hf = R("stage_e_heads.json"), R("stage_f_heads.json")
    if he and hf:
        fz = {h["unit_id"]: h for h in hf["heads"]}
        rows = [{**h, **{k: v for k, v in fz[h["unit_id"]].items() if k.startswith("frozen_pred_")}} for h in he["heads"]]
        emit(files, "heads_qwen3next", "reconstructed_static_value", "prespecified_descriptive", src("stage_e_heads.json", "stage_f_heads.json"),
             {"heads": rows}, ["heldout_pred_*: within-Qwen3-Next held-layer CV; frozen_pred_*: Qwen4-trained predictor applied without refit."])
    f = R("stage_f_transfer.json")
    emit(files, "frozen_transfer", "functional_correspondence_test", "registered_test", src("stage_f_transfer.json", "stage_f_frozen_models.npz"), f,
         THETA + ["z semantics differ (Qwen4 sigmoid gate, Qwen3-Next silu gate); *_noz sets are the prespecified sensitivity.",
                  "F_recal_separately_labelled is a target-model recalibration, not zero-shot transfer."])
    x = R("exploratory_signal_location.json")
    emit(files, "signal_location_exploratory", "exploratory_geometric_interpretation", "exploratory",
         src("exploratory_signal_location.json"), x,
         ["Exploratory partition of the frozen aug set; no p-values; not a predictor search.",
          "Sign agreement of static-weight statistics across two checkpoints is not a mechanism."])
    g = R("stage_g_precision.json")
    emit(files, "precision_robustness", "functional_correspondence_test", "registered_test", src("stage_g_precision.json"), g,
         ["Prospective test of the revised feature set; the Cartography III A2 F2c registered failure is preserved, not corrected.",
          "Quantization effects are reported within checkpoint only and never mixed with checkpoint differences."])
    res = [json.loads(x) for x in (T.RESULTS / "resources.jsonl").read_text().splitlines() if x.strip()] \
        if (T.RESULTS / "resources.jsonl").exists() else []
    emit(files, "resources", "instrument_qualification", "instrument_qualification", src("resources.jsonl"), {"runs": res})
    pp = T.TC / "AR_PRIME_TEMPORAL_COADAPTATION_PROPOSAL.md"
    if pp.exists():
        emit(files, "ar_prime_proposal", "proposed_experiment", "proposed_experiment", src("AR_PRIME_TEMPORAL_COADAPTATION_PROPOSAL.md"),
             {"markdown": pp.read_text()}, ["Proposed study only; nothing was trained in this assignment."])
    manifest = {"schema": SCHEMA, "files": files, "atlas_class_to_mri_evidence_class": MAP,
                "protocol_sha256": T.protocol_sha(), "provenance": W.provenance(__file__, {})}
    (OUT / "manifest.json").write_text(json.dumps(W._clean(manifest), indent=1).replace(HOME, "~"))
    print("exported", len(files), "files to", OUT.relative_to(T.CARTO))


if __name__ == "__main__":
    main()
