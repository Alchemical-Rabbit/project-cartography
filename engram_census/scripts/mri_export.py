"""§21 Versioned machine-readable export for Project MRI's Engram explorer, plus the corpus manifest.

Reads only results/*.json and the store metadata (no recomputation). Every exported file is a
bounded envelope:
  {"schema": "mri.engram_census/1", "section": ..., "evidence_class": <one of MRI's 9 classes>,
   "census_class": <verified_static_fact | measured_distribution | reconstructed_static_value |
                    hypothetical_replacement_diagnostic | proposed_experiment | oracle_label>,
   "sources": [{"path", "sha256"}], "data": ...}
The MRI repository is not modified; SCHEMA.md documents the envelope for Gemini to ingest.

Outputs: export/engram_census_v1/*.json, export/engram_census_v1/manifest.json,
         manifest/corpus_manifest.v1.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import census_common as CC  # noqa: E402

SCHEMA = "mri.engram_census/1"
OUT = CC.EXPORT / "engram_census_v1"
RES = CC.RESULTS
MRI_CLASS = {
    "verified_static_fact": "static_checkpoint_parameter",
    "measured_distribution": "descriptive_statistic",
    "reconstructed_static_value": "reconstructed_computation",
    "hypothetical_replacement_diagnostic": "exploratory_interpretation",
    "proposed_experiment": "proposed_experiment",
    "oracle_label": "oracle_ground_truth",
}
MAX_LIST = 200


_HOME = str(Path.home())


def _dump(obj) -> str:
    """JSON text with the local home directory redacted to '~' (no user paths in shared exports)."""
    return json.dumps(obj, indent=1, default=CC._default).replace(_HOME, "~")


def R(name):
    return json.loads((RES / name).read_text())


def src(*names):
    return [{"path": f"engram_census/results/{n}", "sha256": CC.C.sha256_file(RES / n)} for n in names]


def trim(x, depth=0):
    """Bound list lengths recursively (detail records are capped, never silently resampled)."""
    if isinstance(x, list):
        return [trim(v, depth + 1) for v in x[:MAX_LIST]] + ([{"_truncated": len(x) - MAX_LIST}] if len(x) > MAX_LIST else [])
    if isinstance(x, dict):
        return {k: trim(v, depth + 1) for k, v in x.items() if k != "provenance"}
    return x


def emit(section, census_class, sources, data, files):
    env = {"schema": SCHEMA, "census_version": CC.CENSUS_VERSION, "section": section,
           "census_class": census_class, "evidence_class": MRI_CLASS[census_class],
           "sources": sources, "data": trim(data)}
    p = OUT / f"{section}.json"
    p.write_text(_dump(env))
    files.append({"file": p.name, "section": section, "census_class": census_class,
                  "evidence_class": MRI_CLASS[census_class], "sha256": CC.C.sha256_file(p), "bytes": p.stat().st_size})


def corpus_manifest():
    out = {"manifest_version": "corpus_manifest/1", "census_version": CC.CENSUS_VERSION, "stores": {}}
    for s in ("assays", "historical", "reference"):
        info = json.loads((CC.DATA / f"{s}.store.json").read_text())
        out["stores"][s] = {k: v for k, v in info.items()}
    for n in ("assays_corpus_checks.json", "historical_corpus_checks.json", "address_verification.json"):
        out.setdefault("checks", {})[n] = {"sha256": CC.C.sha256_file(RES / n)}
    p = CC.MANIFEST / "corpus_manifest.v1.json"
    out = json.loads(_dump(out))                    # redact the local home directory before writing
    CC.write_json(p, out, script=__file__)
    return p


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    files: list = []
    mp = corpus_manifest()
    man = json.loads(mp.read_text())
    emit("corpora", "measured_distribution", [{"path": str(mp.relative_to(CC.CARTO)), "sha256": CC.C.sha256_file(mp)}],
         {s: {k: v for k, v in d.items() if k in ("n_sequences", "n_tokens", "population", "source_repo", "source_commit",
                                                     "tokenizer", "token_sha256", "npz_sha256", "records_sha256", "sources",
                                                     "purpose", "panels", "sealed_refused")}
          for s, d in man["stores"].items()}, files)
    av = R("address_verification.json")
    emit("addressing", "verified_static_fact", src("address_verification.json"), av, files)
    th = R("table_head_stats.json")
    emit("table_head_stats", "verified_static_fact", src("table_head_stats.json"), th, files)
    ad = R("access_distributions.json")
    groups = {}
    for g, v in ad["groups"].items():
        e = v["event"]
        groups[g] = {"store": v["store"], "meta": v["meta"],
                     "event": {k: e[k] for k in ("positions", "lookup_events", "distinct_rows", "distinct_rows_bigram",
                                                 "distinct_rows_trigram", "fraction_of_full_table", "distinct_bigram_contexts",
                                                 "distinct_trigram_contexts")},
                     "pooled": {sch: {k: v[sch]["pooled"][k] for k in ("entropy_bits", "effective_rows_exp_entropy",
                                                                         "effective_rows_inverse_simpson", "singleton_fraction_of_rows",
                                                                         "top_share_of_lookups", "rows_needed_for_lookup_share")}
                                for sch in ("event", "prefix", "origin", "content_only_event") if v.get(sch)},
                     "per_head_event": {h: {k: x[k] for k in ("distinct", "entropy_bits", "effective_rows_exp_entropy", "top_share_of_lookups")}
                                        for h, x in e["per_head"].items()}}
    emit("per_head_and_concentration", "measured_distribution", src("access_distributions.json"),
         {"denominators": {"full_table_rows": 160003584, "hash_rows": int(CC.HASH_ROWS),
                           "note": "fraction_of_full_table uses 160,003,584 physical rows; observed-distinct and lookup-event denominators are separate"},
          "groups": groups}, files)
    emit("frequency_curves", "measured_distribution", src("coverage_curves.json"), R("coverage_curves.json")["curves"], files)
    emit("scaffold_attribution", "measured_distribution", src("scaffold_attribution.json"), R("scaffold_attribution.json"), files)
    emit("collisions", "measured_distribution", src("collisions.json"), R("collisions.json"), files)
    if (RES / "overlap.json").exists():
        ov = R("overlap.json")
        emit("overlap_matrices", "measured_distribution", src("overlap.json"),
             {"categories": ov["categories"], "method": ov["method"], "full": ov["full"], "matched": ov["matched"],
              "per_head_full": ov["per_head_full"],
              "caveat": "task-exclusive addresses are not semantic localisation"}, files)
    emit("minimal_pairs", "measured_distribution", src("minimal_pairs.json", "alias_copy_contexts.json"),
         {"pairs": R("minimal_pairs.json"), "alias_copy_contexts": R("alias_copy_contexts.json"),
          "oracle_labels": "dependency classes come from the assay package's exact dependency records (oracle_ground_truth)"}, files)
    emit("surface_forms", "measured_distribution", src("surface_forms.json"), R("surface_forms.json"), files)
    geo = R("geometry.json")
    emit("row_geometry", "reconstructed_static_value", src("geometry.json"),
         {"row_classes": geo["row_classes"], "meta": geo.get("row_class_meta")}, files)
    emit("projected_values", "reconstructed_static_value", src("geometry.json"),
         {"positions": geo["positions"], "gate_join": geo["gate_join"],
          "note": "token-only quantities; gates only where natively recovered (Cartography I); approximate t-9 tap not used"}, files)
    emit("replacement_diagnostics", "hypothetical_replacement_diagnostic", src("geometry.json"),
         {"replacement": geo["replacement"],
          "labels": {"ple25_fallback": "the published PLE25 head rows applied to PLE25-missing buckets (static only)",
                     "hyp_head_mean": "HYPOTHETICAL: our head mean (not Cyronius's method)",
                     "hyp_random_row": "HYPOTHETICAL: seeded random same-head row", "hyp_zero": "HYPOTHETICAL: zero row"}}, files)
    emit("ple25_verification", "verified_static_fact", src("ple25_verification.json", "iq4nl_replica_check.json"),
         {"verification": R("ple25_verification.json"), "fallback_requantization": R("iq4nl_replica_check.json"),
          "authorization": "external checkpoint; NOT authorized as a replacement for the immutable experimental model"}, files)
    cov = R("ple25_coverage.json")
    emit("ple25_coverage", "measured_distribution", src("ple25_coverage.json"), cov, files)
    if (RES / "retention_sim.json").exists():
        rs = R("retention_sim.json")
        rs.pop("definitions", None)
        emit("retention_simulation", "measured_distribution", src("retention_sim.json"),
             {**rs, "note": "static coverage of held-out origins; not behaviour"}, files)
    emit("logebo_static_check", "reconstructed_static_value", src("logebo_check.json"), R("logebo_check.json"), files)
    fx = CC.CENSUS / "results" / "future_experiments.json"
    if fx.exists():
        emit("future_experiments", "proposed_experiment", src("future_experiments.json"), R("future_experiments.json"), files)
    manifest = {"schema": SCHEMA, "census_version": CC.CENSUS_VERSION, "files": files,
                "evidence_class_mapping": MRI_CLASS, "implementation_sha256": CC.implementation_hashes(),
                "provenance": CC.C.provenance(__file__), "mri_repository_modified": False}
    (OUT / "manifest.json").write_text(_dump(manifest))
    tot = sum(f["bytes"] for f in files)
    print(len(files), "files", round(tot / 1e6, 2), "MB")
    for f in files:
        print(f"  {f['file']:40s} {f['census_class']:36s} {f['bytes'] / 1e3:9.1f} kB")


if __name__ == "__main__":
    main()
