"""Stage A: canonical artifact registry and acquisition-planning metadata (no tensor payload).

Records, for stock / Swift / ThinkingCap at their pinned revisions: revision identity, card metadata, the full file
tree with git blob ids, LFS SHA-256 and Xet hashes, commit histories, support-file SHA-256 (config, generation,
tokenizer, templates, processors), safetensors indexes and every shard's JSON header, historical stock weight-file
identities (pre-MTP-update revisions), the local stock copy's SHA-256 verification, Xet CAS reconstruction plans
for every derivative weight file that is not whole-file identical to stock (and their stock counterparts), and the
comparison with Project Temperance's Phase 0 manifests (Kimi). Writes posttraining_anatomy/ARTIFACT_REGISTRY.json
and results/stage_a_xet_plans_summary.json.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pa_common as P  # noqa: E402
import xet_identity as X  # noqa: E402

TEMPERANCE = P.CARTO.parent / "project-temperance"
SUPPORT_DOWNLOAD = ["config.json", "generation_config.json", "tokenizer_config.json", "preprocessor_config.json",
                    "processor_config.json", "video_preprocessor_config.json", "README.md", "model.safetensors.index.json"]
GGUF_EXPORTS = {"swift_gsq_gguf": ("ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF", "e7d39139c8de44ba535ae9b10c56bfa34870f160")}


def git_blob_sha1(b: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()


def tree(repo: str, rev: str) -> list[dict]:
    out, url = [], f"https://huggingface.co/api/models/{repo}/tree/{rev}?recursive=true&expand=true"
    while url:
        body, hdr = P.api_json(url, want_headers=True)
        out += body
        link = hdr.get("Link") or hdr.get("link") or ""
        url = None
        for part in link.split(","):
            if 'rel="next"' in part:
                url = part.split(";")[0].strip().strip("<>")
    keep = ("type", "path", "size", "oid")
    rows = []
    for e in out:
        r = {k: e.get(k) for k in keep}
        if e.get("lfs"):
            r["lfs_sha256"] = e["lfs"]["oid"]
        if e.get("xetHash"):
            r["xet_hash"] = e["xetHash"]
        if e.get("lastCommit"):
            r["last_commit"] = {"id": e["lastCommit"]["id"], "title": e["lastCommit"]["title"], "date": e["lastCommit"]["date"]}
        rows.append(r)
    return sorted(rows, key=lambda r: r["path"])


def _sha_file(path: str) -> tuple[str, str]:
    """sha256 of a local file, streaming with POSIX_FADV_DONTNEED so the page cache is not flooded."""
    h = hashlib.sha256()
    fd = os.open(path, os.O_RDONLY)
    try:
        off = 0
        while True:
            b = os.read(fd, 1 << 24)
            if not b:
                break
            h.update(b)
            os.posix_fadvise(fd, off, len(b), os.POSIX_FADV_DONTNEED)
            off += len(b)
    finally:
        os.close(fd)
    return path, h.hexdigest()


def verify_local_stock(stock_tree: list[dict]) -> dict:
    cache = P.CACHE / "stock_local_sha256.json"
    if cache.exists():
        got = json.loads(cache.read_text())
    else:
        try:
            os.setpriority(os.PRIO_PROCESS, 0, 10)
            subprocess.run(["ionice", "-c3", "-p", str(os.getpid())], check=False)
        except Exception:
            pass
        files = sorted(str(p) for p in P.STOCK_LOCAL.glob("*.safetensors"))
        with ProcessPoolExecutor(4) as ex:
            got = {Path(p).name: h for p, h in ex.map(_sha_file, files)}
        cache.write_text(json.dumps(got, indent=1))
    ref = {r["path"]: r["lfs_sha256"] for r in stock_tree if r.get("lfs_sha256") and r["path"].endswith(".safetensors")}
    small = {}
    for r in stock_tree:
        p = P.STOCK_LOCAL / r["path"]
        if r["type"] == "file" and not r.get("lfs_sha256") and p.exists():
            small[r["path"]] = git_blob_sha1(p.read_bytes()) == r["oid"]
    idx = P.STOCK_LOCAL / "model.safetensors.index.json"
    return {"local_path": "/data/qwen4-reference/stock (read-only)",
            "safetensors_sha256_match": {k: got.get(k) == v for k, v in sorted(ref.items())},
            "all_33_shards_match_pinned_lfs_sha256": all(got.get(k) == v for k, v in ref.items()) and len(ref) == 33,
            "non_lfs_files_git_blob_match": small,
            "index_sha256": P.W.sha256_file(idx), "local_sha256": got}


def main():
    reg = {"subjects": {}, "comparisons": {}}
    trees = {}
    for key, (repo, rev) in P.REPOS.items():
        info = P.api_json(f"https://huggingface.co/api/models/{repo}/revision/{rev}")
        assert info["sha"] == rev, (key, info["sha"], rev)
        commits = P.api_json(f"https://huggingface.co/api/models/{repo}/commits/{rev}")
        trees[key] = tree(repo, rev)
        card = info.get("cardData") or {}
        sub = {"repo": repo, "pinned_revision": rev, "revision_verified": info["sha"] == rev,
               "created_at": info.get("createdAt"), "last_modified_at_revision": info.get("lastModified"),
               "private": info.get("private"), "gated": info.get("gated"), "disabled": info.get("disabled"),
               "card_base_model": card.get("base_model"), "card_license": card.get("license"),
               "card_gated_field": card.get("gated"), "tags": info.get("tags"),
               "commit_history_to_pin": [{"id": c["id"], "date": c["date"], "title": c["title"]} for c in commits],
               "tree": trees[key]}
        # support files: SHA-256 of the exact pinned bytes (small files only; never executed)
        sup = {}
        for f in SUPPORT_DOWNLOAD + [r["path"] for r in trees[key] if r["path"].startswith("tokenizer-compat/")]:
            if any(r["path"] == f for r in trees[key]):
                b = P.fetch(key, f)
                sup[f] = {"bytes": len(b), "sha256": hashlib.sha256(b).hexdigest(), "git_blob_sha1": git_blob_sha1(b)}
        sub["support_file_sha256"] = sup
        # safetensors index + headers
        index = json.loads(P.fetch(key, "model.safetensors.index.json"))
        shards = sorted(set(index["weight_map"].values()))
        hdrs = {}
        n_t, n_bf16, n_i64, el_bf16, el_i64, total = 0, 0, 0, 0, 0, 0
        for s in shards:
            if key == "stock":
                n, h, hsha = P.local_header(s)
            else:
                n, h, hsha = P.remote_header(key, s)
            meta = h.get("__metadata__")
            ts = {k: v for k, v in h.items() if k != "__metadata__"}
            hdrs[s] = {"header_len": n, "header_sha256": hsha, "metadata": meta, "n_tensors": len(ts),
                       "data_bytes": max(v["data_offsets"][1] for v in ts.values())}
            for v in ts.values():
                ne = 1
                for d in v["shape"]:
                    ne *= d
                n_t += 1
                if v["dtype"] == "BF16":
                    n_bf16 += 1; el_bf16 += ne
                elif v["dtype"] == "I64":
                    n_i64 += 1; el_i64 += ne
                total += v["data_offsets"][1] - v["data_offsets"][0]
        sub["index"] = {"sha256": hashlib.sha256(P.fetch(key, "model.safetensors.index.json")).hexdigest(),
                        "metadata": index.get("metadata"), "n_names": len(index["weight_map"]), "files": shards}
        sub["headers"] = hdrs
        sub["schema_counts"] = {"tensors": n_t, "bf16_tensors": n_bf16, "i64_tensors": n_i64, "bf16_elements": el_bf16,
                                "i64_elements": el_i64, "tensor_bytes": total}
        reg["subjects"][key] = sub
        print(key, "registry ok", sub["schema_counts"], flush=True)

    # ---- historical stock weight-file identities (MTP update e45bb952 / c93e56b8; pre-update 849378c8)
    hist = {}
    for c in reg["subjects"]["stock"]["commit_history_to_pin"]:
        if c["id"] == P.REPOS["stock"][1]:
            continue
        if c["title"].startswith("Update MTP weights") or c["id"].startswith("849378c8"):
            t = tree(P.REPOS["stock"][0], c["id"])
            hist[c["id"]] = {"date": c["date"], "title": c["title"],
                             "weights": {r["path"]: {"lfs_sha256": r.get("lfs_sha256"), "xet_hash": r.get("xet_hash"), "size": r["size"]}
                                         for r in t if r["path"].endswith(".safetensors") or r["path"].endswith(".index.json")}}
    reg["stock_historical_weight_files"] = hist

    # ---- local stock copy
    print("verifying local stock shard SHA-256 (ionice idle)...", flush=True)
    reg["local_stock_verification"] = verify_local_stock(trees["stock"])
    print("local stock ok:", reg["local_stock_verification"]["all_33_shards_match_pinned_lfs_sha256"], flush=True)

    # ---- file-level identity across subjects
    def fmap(k):
        return {r["path"]: r for r in trees[k] if r["type"] == "file"}
    F = {k: fmap(k) for k in P.REPOS}
    comp = {}
    for d in P.DERIVS:
        rows = {}
        for path in sorted(set(F["stock"]) | set(F[d])):
            a, b = F["stock"].get(path), F[d].get(path)
            if a is None or b is None:
                rows[path] = "missing_in_stock" if a is None else "missing_in_derivative"
                continue
            if a.get("lfs_sha256") or b.get("lfs_sha256"):
                rows[path] = "identical_lfs_sha256" if a.get("lfs_sha256") == b.get("lfs_sha256") else "different_lfs_sha256"
            else:
                rows[path] = "identical_git_blob" if a["oid"] == b["oid"] else "different_git_blob"
        # historical stock matches for differing weight files
        histmatch = {}
        for path, st in rows.items():
            if path.endswith(".safetensors") and st != "identical_lfs_sha256" and path in F[d]:
                histmatch[path] = [cid for cid, h in hist.items() if h["weights"].get(path, {}).get("lfs_sha256") == F[d][path].get("lfs_sha256")]
        comp[f"stock_vs_{d}"] = {"files": rows, "differing_weight_files_matching_a_historical_stock_revision": histmatch,
                                 "identical_weight_files": sorted(p for p, s in rows.items() if p.endswith(".safetensors") and s == "identical_lfs_sha256"),
                                 "different_weight_files": sorted(p for p, s in rows.items() if p.endswith(".safetensors") and s != "identical_lfs_sha256")}
    rows = {}
    for path in sorted(set(F["swift"]) & set(F["tc"])):
        a, b = F["swift"][path], F["tc"][path]
        if a.get("lfs_sha256") or b.get("lfs_sha256"):
            rows[path] = "identical_lfs_sha256" if a.get("lfs_sha256") == b.get("lfs_sha256") else "different_lfs_sha256"
        else:
            rows[path] = "identical_git_blob" if a["oid"] == b["oid"] else "different_git_blob"
    comp["swift_vs_tc"] = {"files": rows}
    # index / schema identity
    for d in P.DERIVS:
        ws, wd = P.weight_map("stock"), P.weight_map(d)
        same_names = set(ws) == set(wd)
        moved = sorted(n for n in ws if wd.get(n) != ws[n])
        hs = {}
        for n in ws:
            a = P.tensor_loc("stock_local", n)
            b = P.tensor_loc(d, n)
            hs[n] = (a["dtype"] == b["dtype"] and a["shape"] == b["shape"], a["bytes"] == b["bytes"])
        comp[f"stock_vs_{d}"]["schema"] = {"same_tensor_names": same_names, "n_names": len(ws),
                                           "dtype_shape_identical_all": all(v[0] for v in hs.values()),
                                           "tensors_moved_to_other_file": moved,
                                           "header_metadata_stock": reg["subjects"]["stock"]["headers"]["model-00012-of-00033.safetensors"]["metadata"],
                                           "header_metadata_derivative": reg["subjects"][d]["headers"]["model-00012-of-00033.safetensors"]["metadata"]}
    reg["comparisons"] = comp

    # ---- Xet CAS reconstruction plans: every derivative weight file not whole-file identical to stock + stock counterparts
    plans = {}
    need_stock = set()
    for d in P.DERIVS:
        for path in comp[f"stock_vs_{d}"]["different_weight_files"]:
            R = X.reconstruction(d, F[d][path]["xet_hash"])
            plans[f"{d}:{path}"] = {"n_terms": len(R["terms"]), "n_xorbs": len({t["hash"] for t in R["terms"]}),
                                    "bytes": sum(t["unpacked_length"] for t in R["terms"])}
            for n, f in P.weight_map(d).items():
                if f == path:
                    need_stock.add(P.weight_map("stock")[n])
    for path in sorted(need_stock):
        R = X.reconstruction("stock", F["stock"][path]["xet_hash"])
        plans[f"stock:{path}"] = {"n_terms": len(R["terms"]), "n_xorbs": len({t["hash"] for t in R["terms"]}),
                                  "bytes": sum(t["unpacked_length"] for t in R["terms"])}
    # positive control: ThinkingCap shards whole-file identical to stock, reconstructed independently
    for path in ("model-00012-of-00033.safetensors", "model-00001-of-00033.safetensors"):
        R = X.reconstruction("tc", F["tc"][path]["xet_hash"])
        plans[f"tc(identical-control):{path}"] = {"n_terms": len(R["terms"]), "n_xorbs": len({t["hash"] for t in R["terms"]})}
        X.reconstruction("stock", F["stock"][path]["xet_hash"])
    reg["xet_reconstruction_plans"] = {"note": "terms cached in external/xet/ (presigned fetch URLs dropped); see xet_identity.py",
                                       "plans": plans}

    # ---- GGUF conversion artifacts (metadata only; not used for the primary BF16 comparison)
    gg = {}
    for k, (repo, rev) in GGUF_EXPORTS.items():
        t = tree(repo, rev)
        gg[k] = {"repo": repo, "pinned_revision": rev,
                 "files": [{"path": r["path"], "size": r["size"], "lfs_sha256": r.get("lfs_sha256")} for r in t if r["path"].endswith(".gguf")],
                 "role": "publisher GGUF conversion; excluded from the BF16 learned-release comparison (§4)"}
    reg["gguf_exports_not_used"] = gg

    # ---- Kimi / Temperance Phase 0 manifest comparison
    kl = json.loads((TEMPERANCE / "CHECKPOINT_LINEAGE.json").read_text())
    ac = kl["artifact_comparisons"]
    sch = ac["qwen4_tensor_schema"]
    mine = reg["subjects"]["stock"]["schema_counts"]
    km = {"temperance_commit": subprocess.run(["git", "-C", str(TEMPERANCE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
          "schema": {f: {"kimi": sch[k], "measured": {d: reg["subjects"][d]["schema_counts"][m] for d in P.REPOS},
                         "match": all(reg["subjects"][d]["schema_counts"][m] == sch[k] for d in P.REPOS)}
                     for f, k, m in (("tensors", "tensor_names", "tensors"), ("bf16", "bf16_tensors", "bf16_tensors"),
                                     ("i64", "i64_tensors", "i64_tensors"), ("bf16_elements", "bf16_elements", "bf16_elements"),
                                     ("i64_elements", "i64_elements", "i64_elements"), ("bytes", "tensor_bytes", "tensor_bytes"))}}
    wl = {x["comparison"]: x for x in ac["whole_shard_lfs_identity"]}
    km["whole_shard_identity"] = {c: {"kimi_identical": x.get("identical_shards"), "kimi_differing": x.get("differing_shards")}
                                  for c, x in wl.items()}
    km["measured_identical_weight_files"] = {d: comp[f"stock_vs_{d}"]["identical_weight_files"] for d in P.DERIVS}
    sup_k = kl["template_and_support_files"]["identical_raw_file_sha256"]
    km["support_files"] = {f: {"kimi": v, "measured": {d: reg["subjects"][d]["support_file_sha256"].get(f, {}).get("sha256") for d in P.REPOS},
                               "match": all(reg["subjects"][d]["support_file_sha256"].get(f, {}).get("sha256") == v for d in P.REPOS)}
                           for f, v in sup_k.items()}
    km["revisions"] = {n["name"]: n.get("inspected_revision") for n in kl["nodes"] if "Qwen4" in n.get("name", "")}
    reg["kimi_manifest_comparison"] = km
    reg["metadata_bytes_fetched"] = sum(r["bytes"] for r in P._ledger_rows() if r["kind"] != "payload")
    P.write_json("ARTIFACT_REGISTRY.json", reg, __file__, results_dir=P.PA)
    P.write_json("stage_a_xet_plans_summary.json", {"plans": plans}, __file__)


if __name__ == "__main__":
    main()
