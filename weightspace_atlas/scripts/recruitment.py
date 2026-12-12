"""§11 expert-recruitment profiles from existing released routing captures only (PROTOCOL.md §7).

No routing observation is generated. Frames: Phase III/IV NPZ files carrying expert_ids-{28,34},
de-duplicated by l_last-39 hash (Cartography's load_phase3 rule); unit = source group.
Writes results/recruitment_profiles.json and external/cache/recruitment.npz (per-expert arrays).
"""
from __future__ import annotations

import glob
import hashlib
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wsa_common as W  # noqa: E402

VIV = W.ROOT / "project-vivisection"
LAYERS = (28, 34)
PHASES_PRIMARY = ("phase3", "phase4")
PHASES_SENSITIVITY = ("phase5",)          # released, completed; recorded as a deviation (PROTOCOL.md §10)
# MRI temporal tier-1 captures (released; Phase IV C1 and Phase VII D2 prompts) are summarised descriptively.


def load(phases):
    files = []
    for ph in phases:
        files += sorted(glob.glob(str(VIV / ph / "**" / "*.npz"), recursive=True))
    seen, frames = set(), []
    for f in files:
        z = np.load(f)
        if "expert_ids-28" not in z.files or "l_last-39" not in z.files:
            continue
        rel = str(Path(f).relative_to(VIV))
        group = rel.split("/")[0] + "/" + Path(f).stem.split("-s")[0]
        for t in range(z["expert_ids-28"].shape[0]):
            h = hashlib.sha1(z["l_last-39"][t].tobytes()).hexdigest()
            if h in seen:
                continue
            seen.add(h)
            frames.append({"group": group, "file": rel, "t": t,
                           **{f"ids{L}": z[f"expert_ids-{L}"][t].astype(int) for L in LAYERS},
                           **{f"w{L}": z[f"expert_weights-{L}"][t].astype(np.float64) for L in LAYERS}})
    return frames, len(files)


def profiles(frames):
    groups = sorted({f["group"] for f in frames})
    gi = {g: i for i, g in enumerate(groups)}
    out = {"n_frames": len(frames), "n_groups": len(groups)}
    arrays = {}
    for L in LAYERS:
        sel = np.zeros((len(groups), 256))            # frames in group selecting e
        wt = np.zeros((len(groups), 256))             # summed routing weight
        nfr = np.zeros(len(groups))
        co = np.zeros((256, 256))                     # frame-level co-selection count
        for f in frames:
            g = gi[f["group"]]
            nfr[g] += 1
            ids = f[f"ids{L}"]
            sel[g, ids] += 1
            wt[g, ids] += f[f"w{L}"]
            co[np.ix_(ids, ids)] += 1
        rate_g = sel / nfr[:, None]                   # per-group selection rate
        groups_selecting = (sel > 0).sum(0)
        rate = rate_g.mean(0)                         # group-averaged selection rate
        arrays[f"rate{L}"] = rate
        arrays[f"wmean{L}"] = (wt / np.maximum(sel, 1)).sum(0) / np.maximum((sel > 0).sum(0), 1)
        arrays[f"groups_selecting{L}"] = groups_selecting
        arrays[f"co{L}"] = co
        arrays[f"rate_by_group{L}"] = rate_g
        out[f"layer{L}"] = {"experts_ever_selected": int((groups_selecting > 0).sum()),
                            "median_groups_selecting_per_expert": float(np.median(groups_selecting)),
                            "groups_selecting_quantiles": W.q(groups_selecting, (5, 25, 50, 75, 95)),
                            "top1_share_of_selections": float(sel.sum(0).max() / sel.sum()),
                            "gini_selection": float(_gini(sel.sum(0)))}
    return out, arrays, groups


def _gini(x):
    x = np.sort(np.asarray(x, np.float64))
    n = x.size
    return (2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum())


def mri_temporal():
    """Released MRI temporal captures (tier1: expert_ids for all 40 layers). Descriptive only: one group per trajectory."""
    MRI = W.ROOT / "project-mri" / "data" / "temporal"
    traj = {}
    for d in sorted(MRI.iterdir()):
        f = d / "tier1.npz"
        if not f.exists():
            continue
        z = np.load(f)
        if "expert_ids" not in z.files:
            continue
        traj[d.name] = z["expert_ids"].astype(int)            # (steps, 40, 8)
    base = {}
    for k in traj:                                            # *_arch / *_count re-captures of one prompt are one group
        base.setdefault(k.replace("_arch", "").replace("_count", ""), []).append(k)
    groups = {g: np.concatenate([traj[k] for k in ks]) for g, ks in base.items()}
    sel = np.zeros((len(groups), 40, 256))
    for gi, (g, ids) in enumerate(groups.items()):
        for L in range(40):
            sel[gi, L] = np.bincount(ids[:, L].ravel(), minlength=256) / ids.shape[0]
    gs = (sel > 0).sum(0)
    return {"captures": {k: list(v.shape) for k, v in traj.items()}, "groups": {g: ks for g, ks in base.items()},
            "n_groups": len(groups), "steps_total": int(sum(v.shape[0] for v in traj.values())),
            "median_groups_selecting_per_expert_by_layer": {L: float(np.median(gs[L])) for L in range(40)},
            "experts_ever_selected_by_layer": {L: int((gs[L] > 0).sum()) for L in range(40)},
            "note": "consecutive generation steps are dependent; a trajectory is one group. Insufficient for inference (<50 groups)."}, sel


def main():
    res = {}
    fr, nf = load(PHASES_PRIMARY)
    prim, arrays, groups = profiles(fr)
    prim["n_files_scanned"] = nf
    rule_ok = prim["n_groups"] >= 50 and all(prim[f"layer{L}"]["median_groups_selecting_per_expert"] >= 5 for L in LAYERS)
    prim["section7_rule"] = {"min_groups": 50, "min_median_groups_per_expert": 5, "passes": bool(rule_ok)}
    res["primary_phase3_4"] = prim
    fr5, nf5 = load(PHASES_PRIMARY + PHASES_SENSITIVITY)
    sens, arrays5, _ = profiles(fr5)
    sens["n_files_scanned"] = nf5
    sens["section7_rule_would_pass"] = bool(sens["n_groups"] >= 50 and all(sens[f"layer{L}"]["median_groups_selecting_per_expert"] >= 5 for L in LAYERS))
    res["sensitivity_phase3_4_5"] = sens
    res["p2_status"] = "inferential" if rule_ok else "descriptive_only (PROTOCOL §7); acquisition specification written"
    res["groups_primary"] = groups
    res["mri_temporal_descriptive"], sel_mri = mri_temporal()
    arrays["mri_temporal_rate_by_group_layer"] = sel_mri
    W.CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(W.CACHE / "recruitment.npz", **arrays, **{f"s5_{k}": v for k, v in arrays5.items()})
    W.write_json("recruitment_profiles.json", res, __file__, {"protocol_sha256": W.sha256_file(W.WSA / "PROTOCOL.md")})


if __name__ == "__main__":
    main()
