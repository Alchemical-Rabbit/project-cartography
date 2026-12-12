"""§20 versioned machine-readable export for Project MRI: schema mri.weightspace_atlas/1.

Reads only weightspace_atlas/results/*.json and manifest/*.json (no recomputation). Every file is an envelope
  {"schema": "mri.weightspace_atlas/1", "section", "atlas_class", "evidence_class", "sources": [{path, sha256}],
   "caveats": [...], "data": ...}
atlas_class (the §20 distinctions) -> MRI evidence_class (mri/evidence.py, 9 classes):
  static_checkpoint_parameter          -> static_checkpoint_parameter
  reconstructed_static_value           -> reconstructed_computation      (h0, HC write weights: exact static arithmetic)
  learned_weight_space_embedding       -> descriptive_statistic          (Theta latents; proposal: a dedicated MRI class)
  conventional_numerical_feature       -> descriptive_statistic
  instrument_qualification             -> descriptive_statistic          (reproducibility, controls, reconstruction)
  functional_correspondence_test       -> descriptive_statistic          (held-out tests against independent labels)
  independently_measured_behavior      -> descriptive_statistic          (aggregates of released native captures)
  exploratory_geometric_interpretation -> exploratory_interpretation
  proposed_experiment                  -> proposed_experiment
No semantic class labels for experts or heads are exported (none were computed). MRI is not modified.
Outputs: export/weightspace_atlas_v1/*.json + manifest.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wsa_common as W  # noqa: E402

SCHEMA = "mri.weightspace_atlas/1"
OUT = W.WSA / "export" / "weightspace_atlas_v1"
MAP = {"static_checkpoint_parameter": "static_checkpoint_parameter",
       "reconstructed_static_value": "reconstructed_computation",
       "learned_weight_space_embedding": "descriptive_statistic",
       "conventional_numerical_feature": "descriptive_statistic",
       "instrument_qualification": "descriptive_statistic",
       "functional_correspondence_test": "descriptive_statistic",
       "independently_measured_behavior": "descriptive_statistic",
       "exploratory_geometric_interpretation": "exploratory_interpretation",
       "proposed_experiment": "proposed_experiment"}
MAX_LIST = 1000
HOME = str(Path.home())


def R(name):
    p = W.RESULTS / name
    return json.loads(p.read_text()) if p.exists() else None


def src(*names):
    out = []
    for n in names:
        p = (W.RESULTS / n) if (W.RESULTS / n).exists() else (W.WSA / n)
        if p.exists():
            out.append({"path": str(p.relative_to(W.CARTO)), "sha256": W.sha256_file(p)})
    return out


def trim(x):
    if isinstance(x, list):
        return [trim(v) for v in x[:MAX_LIST]] + ([{"_truncated": len(x) - MAX_LIST}] if len(x) > MAX_LIST else [])
    if isinstance(x, dict):
        return {k: trim(v) for k, v in x.items() if k != "provenance"}
    return x


def emit(files, section, atlas_class, sources, data, caveats=()):
    if data is None:
        return
    env = {"schema": SCHEMA, "section": section, "atlas_class": atlas_class, "evidence_class": MAP[atlas_class],
           "sources": sources, "caveats": list(caveats), "data": trim(data)}
    p = OUT / f"{section}.json"
    p.write_text(json.dumps(W._clean(env), indent=1).replace(HOME, "~"))
    files.append({"file": p.name, "section": section, "atlas_class": atlas_class, "evidence_class": MAP[atlas_class],
                  "sha256": W.sha256_file(p), "bytes": p.stat().st_size})


THETA_CAVEATS = [
    "Theta-200M latents (posterior mean); embedding = mean of valid token latents per tensor (upstream rule).",
    "Theta was not trained on Qwen4; Qwen names are absent from its metadata store; metadata are fixed store strings (PROTOCOL §3).",
    "Pooled embeddings are not invariant to function-preserving permutations (B4 'narrow'): interpret only alongside permutation-invariant summaries.",
    "Reconstruction R2 ~0.54 on Qwen4 expert tensors, close to a random 128-d linear code (~0.50).",
]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    files = []
    M = W.WSA / "manifest"
    man = {n: json.loads((M / n).read_text()) for n in ("theta_checkpoints.v1.json", "theta_source.v1.json", "subject_bytes.v1.json")
           if (M / n).exists()}
    emit(files, "provenance_subject", "static_checkpoint_parameter", src("manifest/subject_bytes.v1.json", "adapter_verification.json"),
         {"subject_bytes": man.get("subject_bytes.v1.json"), "adapter_verification": R("adapter_verification.json")})
    emit(files, "provenance_theta", "instrument_qualification", src("manifest/theta_checkpoints.v1.json", "manifest/theta_source.v1.json"),
         {"checkpoints": man.get("theta_checkpoints.v1.json"), "source": man.get("theta_source.v1.json")})
    a = R("stage_a_contract.json")
    emit(files, "encoding_configuration", "instrument_qualification", src("stage_a_contract.json", "PROTOCOL.md"), {
        "token": "256 consecutive values of one row; rows split into ceil(width/256) tokens, last zero-padded; tensors <= 2 wide packed",
        "window_tokens": 2048, "windows_independent": True, "latent_per_token": 128,
        "positional_code": "sinusoid of (row, column chunk); tensor index unused",
        "normalization": "none (raw dequantized values; Theta applies none)",
        "latent": "posterior mean (sampler.fc_mean); no stochastic sampling",
        "aggregation": {"tensor": "mean of valid token latents", "expert_joint": "concat(gate, up, down) = 384-d",
                        "gdn_head_strict": "concat(q_k, k_k, v_j, z_j) = 512-d with k = j mod 16",
                        "gdn_head_primary": "strict + (beta_j, alpha_j) row-token means = 768-d"},
        "geometry": {"expert": "state dict [gate, up, down]: 2 windows per tensor", "gdn": "[q_k,k_k] and [v_j,z_j] one window each; [beta, alpha] one window per layer",
                     "hc_inject": "one (4 x 8192) tensor, one window", "engram_row": "each (1 x 128) row in its own window"},
        "metadata_rules": R("stage_b2_metadata.json")["strings"] if R("stage_b2_metadata.json") else None,
        "contract_measurements": a})
    emit(files, "reproducibility", "instrument_qualification", src("stage_b1_reproducibility.json"), R("stage_b1_reproducibility.json"))
    nc = {k: R(f) for k, f in (("B2_metadata", "stage_b2_metadata.json"), ("B3_window", "stage_b3_window.json"),
                                ("B4_symmetry", "stage_b4_symmetry.json"), ("B5_quantization", "stage_b5_quantization.json"),
                                ("B6_random_controls", "stage_b6_controls.json"))}
    if nc["B5_quantization"]:
        for p in nc["B5_quantization"]["by_precision"].values():
            p.pop("rows", None)
    emit(files, "negative_controls", "instrument_qualification",
         src("stage_b2_metadata.json", "stage_b3_window.json", "stage_b4_symmetry.json", "stage_b5_quantization.json", "stage_b6_controls.json"), nc)
    emb = R("expert_embeddings.json")
    units = R("expert_atlas_units.json")
    if emb and units:
        emit(files, "expert_units", "static_checkpoint_parameter", src("expert_atlas_units.json"),
             {"units": [{k: u[k] for k in ("unit_id", "layer", "expert")} for u in units["units"]],
              "slices": units["slices"], "shared_slices": units["shared_slices"]})
        emit(files, "expert_embeddings", "learned_weight_space_embedding", src("expert_embeddings.json"),
             {"unit_ids": emb["unit_ids"], "theta_joint_384": emb["theta_joint_384"], "theta_pca16_routed": emb["theta_pca16_routed"],
              "embedding_id": "theta-200M@1ca50ef0|bf16|generic|mean-pool|joint[gate,up,down]"}, THETA_CAVEATS)
        emit(files, "expert_conventional_features", "conventional_numerical_feature", src("expert_embeddings.json"),
             {"unit_ids": emb["unit_ids"], "names": emb["conventional_names"], "values": emb["conventional_joint"],
              "pca16_routed": emb["conventional_pca16_routed"]})
    c = R("stage_c_expert_atlas.json")
    if c:
        emit(files, "expert_tests", "functional_correspondence_test", src("stage_c_expert_atlas.json"), {"P1_layer_rank": c["P1_layer_rank"]},
             ["Layer rank is an architectural label, not a function; P1 asks whether Theta adds depth information beyond conventional statistics."])
        emit(files, "expert_geometry_exploratory", "exploratory_geometric_interpretation", src("stage_c_expert_atlas.json"), c["exploratory"],
             THETA_CAVEATS + ["Exploratory: no clustering or labelling is confirmatory; no semantic expert classes are provided."])
    emit(files, "recruitment_profiles", "independently_measured_behavior", src("recruitment_profiles.json"), R("recruitment_profiles.json"),
         ["Selection frequency is not functional contribution; co-recruitment does not imply shared computation.",
          "PROTOCOL §7 rule failed (median expert selected in 3 of 95 groups): P2 reported descriptively only."])
    d = R("stage_d_gdn.json"); g = R("gdn_heads.json")
    if d and g:
        emit(files, "gdn_heads", "reconstructed_static_value", src("gdn_heads.json"),
             {"heads": [{k: h[k] for k in ("unit_id", "layer", "value_head_gguf", "key_head_gguf", "value_head_hf", "log10_h0", "dead_alpha", "alpha_row_norm")}
                        for h in g["heads"]], "h0": "ln2 / -(softplus(dt_bias) * a) at alpha = 0 (Cartography II recurrent_timescales)"})
        emit(files, "gdn_embeddings", "learned_weight_space_embedding", src("gdn_heads.json"),
             {"theta_strict_pca16": g["theta_strict_pca16"], "conventional_strict_pca16": g["conventional_strict_pca16"],
              "heldout_predictions": [{k: h[k] for k in ("unit_id", "heldout_pred_theta_strict", "heldout_pred_conv_strict")} for h in g["heads"]]},
             THETA_CAVEATS)
        emit(files, "gdn_tests", "functional_correspondence_test", src("stage_d_gdn.json"), {k: v for k, v in d.items() if not k.startswith("exploratory")})
        emit(files, "gdn_taxonomy_exploratory", "exploratory_geometric_interpretation", src("stage_d_gdn.json"),
             {k: v for k, v in d.items() if k.startswith("exploratory")}, ["k-means k=4 fixed in advance; no cluster is a semantic class."])
    emit(files, "hc_sensitivity", "functional_correspondence_test", src("stage_e_hc.json", "stage_e_uncertainty.json"),
         {"stage_e": R("stage_e_hc.json"), "bootstrap_intervals": R("stage_e_uncertainty.json")},
         ["Units are static in-memory perturbations of the block-0 inject rows; target is exact static arithmetic, not runtime behaviour."])
    emit(files, "engram_qualification", "instrument_qualification", src("stage_f_engram.json"), R("stage_f_engram.json"))
    d1 = R("stage_d_gdn_1B.json"); g1 = R("gdn_heads_1B.json")
    if d1 and g1:
        a1 = ["Addendum A1: post-hoc, user-authorized Theta-1B replication of P3 only (PROTOCOL_ADDENDUM_1B_GDN.md); "
              "overrides the frozen §8 baseline stop for this question; P1, P2, P4 not re-run at 1B."]
        emit(files, "gdn_embeddings_1B", "learned_weight_space_embedding", src("gdn_heads_1B.json", "PROTOCOL_ADDENDUM_1B_GDN.md"),
             {"theta_strict_pca16": g1["theta_strict_pca16"],
              "heldout_predictions": [{k: h[k] for k in ("unit_id", "heldout_pred_theta_strict")} for h in g1["heads"]]},
             [c.replace("Theta-200M", "Theta-1B") for c in THETA_CAVEATS] + a1)
        emit(files, "gdn_tests_1B", "functional_correspondence_test", src("stage_d_gdn_1B.json", "PROTOCOL_ADDENDUM_1B_GDN.md"),
             {k: v for k, v in d1.items() if not k.startswith("exploratory")}, a1)
    fr, fq = R("gdn_followup_roles.json"), R("gdn_followup_quant.json")
    if fr and fq:
        emit(files, "gdn_followup", "functional_correspondence_test",
             src("gdn_followup_roles.json", "gdn_followup_quant.json", "PROTOCOL_ADDENDUM_A2_GDN_FOLLOWUP.md"),
             {"F1_role_ablation": fr, "F2_quantization_stability": fq},
             ["Addendum A2: user-requested follow-up, frozen before its analyses; post hoc relative to PROTOCOL.md.",
              "Role-level increments locate where the learned code carries timescale information; they are not mechanism claims."])
    emit(files, "size_comparison", "instrument_qualification", src("size_comparison.json", "size_gdn_qualify_200M.json", "size_gdn_qualify_1B.json"),
         R("size_comparison.json"))
    res = [json.loads(l) for l in (W.RESULTS / "resources.jsonl").read_text().splitlines() if l.strip()]
    emit(files, "resources", "instrument_qualification", src("resources.jsonl", "gpu_benchmark.json"),
         {"runs": res, "gpu_benchmark_theta_1B": R("gpu_benchmark.json")},
         ["GPU benchmark: user-authorized, Theta encoder only (PROTOCOL §10 item 14); GPU latents used for timing/agreement only."])
    pp = W.WSA / "proposals.json"
    if pp.exists():
        emit(files, "proposals", "proposed_experiment", [{"path": str(pp.relative_to(W.CARTO)), "sha256": W.sha256_file(pp)}],
             json.loads(pp.read_text()))
    manifest = {"schema": SCHEMA, "files": files, "atlas_class_to_mri_evidence_class": MAP,
                "proposal_for_mri": "add a 'learned_weight_embedding' evidence class so learned-encoder outputs are not folded into descriptive_statistic",
                "provenance": W.provenance(__file__, {})}
    (OUT / "manifest.json").write_text(json.dumps(W._clean(manifest), indent=1).replace(HOME, "~"))
    print("exported", len(files), "files to", OUT.relative_to(W.CARTO))


if __name__ == "__main__":
    main()
