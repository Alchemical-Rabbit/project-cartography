"""Offline checks of published Cartography evidence. Python 3.12+, standard library."""
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
A1 = "posttraining_anatomy/addenda/A1_swift_ple"
EXPORTS = {
    "engram_census/export/engram_census_v1": 18,
    "weightspace_atlas/export/weightspace_atlas_v1": 23,
    "temporal_coadaptation/export/temporal_coadaptation_v1": 12,
    "posttraining_anatomy/export/posttraining_anatomy_v1": 12,
    f"{A1}/export/mri_swift_ple_a1_v1": 1,
}


def read(name):
    return json.loads((ROOT / name).read_bytes())


def check(condition, message):
    if not condition:
        raise ValueError(message)


def exports():
    for folder, expected in EXPORTS.items():
        entries = read(f"{folder}/manifest.json")["files"]
        check(len(entries) == len({e["file"] for e in entries}) == expected, folder)
        for entry in entries:
            path = ROOT / folder / entry["file"]
            data = path.read_bytes()
            check(len(data) == entry["bytes"], f"Incorrect size: {path}")
            check(hashlib.sha256(data).hexdigest() == entry["sha256"], f"Checksum mismatch: {path}")
    print(f"MRI exports   {sum(EXPORTS.values())} files across {len(EXPORTS)} manifests match")


def held_out_layers():
    base = "weightspace_atlas/results/"
    heads = read(base + "gdn_heads.json")["heads"]
    strict = read(base + "stage_d_gdn.json")["P3_strict"]
    check(len(heads) == 960, "Expected 960 Qwen4 heads")
    mean = statistics.fmean(h["log10_h0"] for h in heads)
    total = sum((h["log10_h0"] - mean) ** 2 for h in heads)
    for column, label in [("conv", "conventional"), ("theta", "theta")]:
        error = sum((h["log10_h0"] - h[f"heldout_pred_{column}_strict"]) ** 2 for h in heads)
        r2 = 1 - error / total
        check(math.isclose(r2, strict[label]["r2"], abs_tol=1e-9), f"{label} R2 mismatch: {r2}")
    print("III  Both held-out R² scores match across 960 Qwen4 heads")


def transfer():
    # Stage F pools all heads after centering each variable within each layer.
    # Taking the mean of the layer correlations gives a different statistic.
    base = "temporal_coadaptation/results/stage_f_"
    report = read(base + "transfer.json")
    layers = defaultdict(list)
    for head in read(base + "heads.json")["heads"]:
        layers[head["layer"]].append(head)
    check(len(layers) == 36, "Unexpected layer count")
    actual, predicted = [], []
    for layer, heads in layers.items():
        check({h["value_head"] for h in heads} == set(range(32)) and len(heads) == 32,
              f"Incomplete value heads in layer {layer}")
        for key, output in [("log10_h0", actual), ("frozen_pred_aug", predicted)]:
            values = [h[key] for h in heads]
            mean = statistics.fmean(values)
            output.extend(x - mean for x in values)
    rho = statistics.correlation(actual, predicted, method="ranked")
    expected = report["F1_registered"]["F1a_aug"]["observed"]
    check(math.isclose(rho, expected, abs_tol=1e-10), f"F1a mismatch: {rho} vs {expected}")
    print(f"IV   Frozen transfer across {len(actual):,} heads, pooled within-layer Spearman {rho:.6f}")


def main():
    inventory = read("inventory/tensor_inventory.json")
    tensors = inventory["tensors"]
    check(len(tensors) == len({t["name"] for t in tensors}) == 912, "Unexpected inventory")
    check(all(t["q4"]["n_params"] == t["bf16"]["n_params"] for t in tensors), "Tensor size mismatch")
    print("I    912 unique tensors with matching Q4 and BF16 parameter counts")

    event = read("engram_census/results/access_distributions.json")["groups"]["assays:all"]["event"]
    fraction = event["distinct_rows"] / 160_003_584
    check(math.isclose(fraction, event["fraction_of_full_table"]), "Engram coverage mismatch")
    print(f"II   {event['distinct_rows']:,} distinct assay rows cover {fraction:.4%} of the table")

    held_out_layers()
    transfer()
    cert = read(f"{A1}/SWIFT_PLE_EQUALITY_CERTIFICATE.json")
    parts = cert["parts"]
    check(cert["disposition"] == "PASS" and [p["part"] for p in parts] == list(range(128)),
          "Swift certificate disposition or part count changed")
    for p in parts:
        check(p["unresolved_bytes"] == p["differing_bytes"] == 0
              and p["proven_bytes"] + p["compared_bytes"] == p["bytes"]
              and p["swift_payload_sha256"] == p["stock_payload_sha256"], p["canonical_name"])
    print("V    Swift certificate accounts for all 128 Engram parts")
    exports()


if __name__ == "__main__":
    main()
