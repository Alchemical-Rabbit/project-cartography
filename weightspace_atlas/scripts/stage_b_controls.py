"""Stage B: negative controls and representation qualification (PROTOCOL.md §4, §8).

  b1  exact identity / determinism / reconstruction fidelity (vs PCA-128 and random-128 linear codecs)
  b2  metadata leakage: weights x metadata variance decomposition, layer leakage, role swap
  b3  window placement / neighbour context, token-matched
  b4  function-preserving permutations (synthetic networks + bounded in-memory Qwen4 copies)
  b5  quantization controls (bf16 vs stock q4 vs plain requant Q8_0 / Q4_K)
  b6  random, shuffled and spectrum-preserving controls; real-vs-control discrimination

Usage: python stage_b_controls.py {b1,b2,b3,b4,b5,b6}
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wsa_common as W  # noqa: E402
import theta_runtime as TR  # noqa: E402
import atlas_lib as AL  # noqa: E402
import features as F  # noqa: E402
import gguf_adapter as A  # noqa: E402
import lape_rules as LR  # noqa: E402
import torch  # noqa: E402

EXTRA = {"protocol_sha256": AL.PROTOCOL_SHA}
PILOT_LAYERS = [19, 34]
PILOT_EXPERTS = AL.ROSTER_EXPERTS[:4]


def dist(a, b):
    return float(np.linalg.norm(np.asarray(a, np.float64) - np.asarray(b, np.float64)))


def d_between(units: list[dict], role: str, kind: str = "theta") -> float:
    return AL.pairwise_median([u[f"{kind}:{role}"] for u in units])


# ====================================================================== B1
def b1(th):
    out = {"units": [f"L{L}.E{e}" for L in PILOT_LAYERS for e in PILOT_EXPERTS]}
    strs = AL.expert_lape_strings("generic", 19)
    rep, bs, order, thr = [], [], [], []
    recon = {}
    for L in PILOT_LAYERS:
        for e in PILOT_EXPERTS:
            sl = A.expert(L, e, "bf16")
            tensors = [(s.role, a) for s, a in sl]
            lp = AL.lape(th, strs)
            e1 = th.encode(tensors, lp, batch_size=1)
            e2 = th.encode(tensors, lp, batch_size=1)
            e3 = th.encode(tensors, lp, batch_size=6)
            e4 = th.encode(tensors[::-1], {k: lp[k] for k, _ in tensors[::-1]}, batch_size=1)
            torch.set_num_threads(8)
            e5 = th.encode(tensors, lp, batch_size=1)
            torch.set_num_threads(W.THREADS)
            sd = float(e1.latents[e1.valid].std())
            rep.append(float(np.abs(e1.latents - e2.latents).max()) / sd)
            bs.append(float(np.abs(e1.latents - e3.latents).max()) / sd)
            thr.append(float(np.abs(e1.latents - e5.latents).max()) / sd)
            # ordering: per-tensor token latents must match after reordering the state dict
            od = 0.0
            for i, (r, _) in enumerate(tensors):
                j = [k for k, _ in tensors[::-1]].index(r)
                od = max(od, float(np.abs(e1.token_latents(i) - e4.token_latents(j)).max()) / sd)
            order.append(od)
            if L == 19 and e == PILOT_EXPERTS[0]:
                np.save(W.CACHE / "b1_parent_L19.npy", e1.latents)
            rec, _ = th.decode(e1, tensors, lp)
            for (r, arr), rc in zip(tensors, rec):
                X = F.tokens_of(arr)
                mu = X.mean(0)
                Xc = X - mu
                _, _, vt = np.linalg.svd(Xc, full_matrices=False)
                pca = mu + Xc @ vt[:128].T @ vt[:128]
                R = np.random.default_rng(1).standard_normal((128, 256))
                Q, _ = np.linalg.qr(R.T)
                rnd = mu + Xc @ Q @ Q.T
                recon.setdefault(r, []).append({"theta": TR.recon_metrics(arr, rc)["r2"],
                                                "pca128_same_tensor": TR.recon_metrics(X, pca)["r2"],
                                                "random128_subspace": TR.recon_metrics(X, rnd)["r2"],
                                                "theta_rel_err": TR.recon_metrics(arr, rc)["rel_err"],
                                                "theta_cos": TR.recon_metrics(arr, rc)["cos"]})
    # new process
    child = W.CACHE / "b1_child_L19.npy"
    subprocess.run([sys.executable, "-I", __file__, "b1child", str(child)], check=True)
    par = np.load(W.CACHE / "b1_parent_L19.npy"); ch = np.load(child)
    out["max_abs_diff_over_token_sd"] = {"repeat_in_process": max(rep), "batch1_vs_batch6": max(bs),
                                         "state_dict_order_reversed": max(order), "threads16_vs_8": max(thr),
                                         "new_process": float(np.abs(par - ch).max()) / float(par.std())}
    out["technical_floor"] = max(out["max_abs_diff_over_token_sd"].values())
    out["reconstruction_r2"] = {r: {k: W.q([x[k] for x in v], (0, 50, 100)) for k in v[0]} for r, v in recon.items()}
    out["pass"] = out["technical_floor"] <= 1e-3
    W.write_json("stage_b1_reproducibility.json", out, __file__, EXTRA)


def b1child(path):
    th = TR.Theta("200M")
    sl = A.expert(19, PILOT_EXPERTS[0], "bf16")
    enc = th.encode([(s.role, a) for s, a in sl], AL.lape(th, AL.expert_lape_strings("generic", 19)), batch_size=1)
    np.save(path, enc.latents)


# ====================================================================== B2
def b2(th):
    layers, experts = [7, 19, 28, 39], AL.ROSTER_EXPERTS[:3]
    conds = ["generic", "layer_indexed", "layer_permuted", "role_swapped", "foreign_same_shape", "zero"]
    U = {(L, e, c): AL.expert_unit(th, L, e, "bf16", c) for L in layers for e in experts for c in conds}
    out = {"layers": layers, "experts": experts, "conditions": conds,
           "strings": {c: (LR.expert_strings_for(c, 19) if c in ("layer_indexed", "layer_permuted") else LR.expert_strings()[c]) for c in conds},
           "note_layer_conditions": "layer_indexed uses N = layer; layer_permuted uses N = derangement(layer) (strings above show layer 19)"}
    # variance decomposition: units (L,e) x conditions, per role and joint
    dec = {}
    for role in list(AL.ROLES) + ["joint"]:
        Z = np.array([[(AL.joint(U[(L, e, c)]) if role == "joint" else U[(L, e, c)][f"theta:{role}"]) for c in conds]
                      for L in layers for e in experts])               # [units, conds, d]
        g = Z.mean((0, 1))
        ss_t = ((Z - g) ** 2).sum()
        ss_w = Z.shape[1] * ((Z.mean(1) - g) ** 2).sum()
        ss_m = Z.shape[0] * ((Z.mean(0) - g) ** 2).sum()
        dec[role] = {"eta2_weights": float(ss_w / ss_t), "eta2_metadata": float(ss_m / ss_t),
                     "eta2_interaction": float(1 - (ss_w + ss_m) / ss_t)}
        # excluding the out-of-distribution zero vector
        Z2 = Z[:, :5]
        g2 = Z2.mean((0, 1)); t2 = ((Z2 - g2) ** 2).sum()
        dec[role]["without_zero"] = {"eta2_weights": float(Z2.shape[1] * ((Z2.mean(1) - g2) ** 2).sum() / t2),
                                     "eta2_metadata": float(Z2.shape[0] * ((Z2.mean(0) - g2) ** 2).sum() / t2)}
    out["variance_decomposition_pooled"] = dec
    # displacement relative to between-expert distance (same layer, generic)
    disp = {}
    for role in AL.ROLES:
        db = np.median([d_between([U[(L, e, "generic")] for e in experts], role) for L in layers])
        disp[role] = {"D_between_generic": db}
        for c in conds[1:]:
            dd = [dist(U[(L, e, c)][f"theta:{role}"], U[(L, e, "generic")][f"theta:{role}"]) for L in layers for e in experts]
            disp[role][c] = {"median_displacement": float(np.median(dd)), "ratio_to_D_between": float(np.median(dd) / db)}
    out["metadata_displacement"] = disp
    # layer leakage: leave-one-expert-out nearest-centroid layer classification
    leak = {}
    for c in ["generic", "layer_indexed", "layer_permuted", "zero"]:
        for kind in ("theta", "conv", "rp"):
            acc_true = acc_perm = 0
            n = 0
            for e in experts:
                tr = [(L, x) for L in layers for x in experts if x != e]
                cent = {L: np.mean([AL.joint(U[(L, x, c)], kind) for LL, x in tr if LL == L], 0) for L in layers}
                if kind == "conv":
                    allc = np.array([AL.joint(U[(L, x, c)], kind) for L, x in tr])
                    mu, sd = allc.mean(0), allc.std(0) + 1e-12
                    cent = {L: (v - mu) / sd for L, v in cent.items()}
                for L in layers:
                    z = AL.joint(U[(L, e, c)], kind)
                    if kind == "conv":
                        z = (z - mu) / sd
                    pred = min(layers, key=lambda LL: np.linalg.norm(z - cent[LL]))
                    acc_true += pred == L
                    acc_perm += pred == LR.derangement(L)
                    n += 1
            leak[f"{c}:{kind}"] = {"acc_true_layer": acc_true / n, "acc_deranged_layer": acc_perm / n, "chance": 1 / len(layers)}
    out["layer_classification_leave_one_expert_out"] = leak
    # role swap: does a gate encoded with the up string move toward up?
    rs = []
    for L in layers:
        for e in experts:
            g_sw = U[(L, e, "role_swapped")]["theta:gate"]
            rs.append({"to_own_gate_generic": dist(g_sw, U[(L, e, "generic")]["theta:gate"]),
                       "to_own_up_generic": dist(g_sw, U[(L, e, "generic")]["theta:up"]),
                       "gate_up_generic_distance": dist(U[(L, e, "generic")]["theta:gate"], U[(L, e, "generic")]["theta:up"])})
    out["role_swap"] = {k: float(np.median([r[k] for r in rs])) for k in rs[0]}
    gen = dec["joint"]
    out["criterion"] = {"eta2_weights_joint": gen["eta2_weights"], "eta2_metadata_joint": gen["eta2_metadata"],
                        "max_ratio_generic_to_layer_indexed": max(disp[r]["layer_indexed"]["ratio_to_D_between"] for r in AL.ROLES)}
    c = out["criterion"]
    out["decision"] = ("stop" if c["eta2_weights_joint"] < 0.05 else
                       "pass" if (c["eta2_metadata_joint"] < c["eta2_weights_joint"] and c["max_ratio_generic_to_layer_indexed"] < 1) else "narrow")
    W.write_json("stage_b2_metadata.json", out, __file__, EXTRA)


# ====================================================================== B3
def b3(th):
    strs = AL.expert_lape_strings("generic", 19)["gate"]
    res = []
    for L in PILOT_LAYERS:
        gates = {e: A.expert(L, e, "bf16")[0][1] for e in AL.ROSTER_EXPERTS[:6]}
        base = {e: AL.encode_tensors(th, [("t", gates[e])], {"t": strs}, f"b3/L{L}_E{e}_aligned", keep_tokens=True, baselines=False)
                for e in gates}
        tb = []
        es = list(gates)
        for i in range(len(es)):
            for j in range(i + 1, len(es)):
                tb.append(float(np.linalg.norm(base[es[i]]["tok:t"].astype(np.float64) - base[es[j]]["tok:t"].astype(np.float64), axis=1).mean()))
        tok_between = float(np.median(tb))
        pooled_between = AL.pairwise_median([base[e]["theta:t"] for e in es])
        for e in PILOT_EXPERTS:
            nb1, nb2 = [x for x in es if x != e][:2]
            arms = [(nb1, 64), (nb1, 128), (nb1, 192), (nb2, 128)]
            for nb, rows in arms:
                u = AL.encode_tensors(th, [("f", gates[nb][:rows]), ("t", gates[e])], {"f": strs, "t": strs},
                                      f"b3/L{L}_E{e}_nb{nb}_r{rows}", keep_tokens=True, baselines=False)
                dtok = np.linalg.norm(u["tok:t"].astype(np.float64) - base[e]["tok:t"].astype(np.float64), axis=1)
                res.append({"layer": L, "expert": e, "neighbour": nb, "offset_tokens": rows * 8,
                            "token_matched_displacement_mean": float(dtok.mean()),
                            "ratio_to_token_matched_between_expert": float(dtok.mean() / tok_between),
                            "pooled_displacement": dist(u["theta:t"], base[e]["theta:t"]),
                            "ratio_pooled_to_D_between": dist(u["theta:t"], base[e]["theta:t"]) / pooled_between,
                            "token_matched_between_expert_median": tok_between, "pooled_D_between": pooled_between})
    # neighbour identity at fixed offset (128 rows): compare nb1 vs nb2 arms directly
    nbid = []
    for L in PILOT_LAYERS:
        for e in PILOT_EXPERTS:
            es = [x for x in AL.ROSTER_EXPERTS[:6] if x != e][:2]
            a = np.load(W.CACHE / th.tag / f"b3/L{L}_E{e}_nb{es[0]}_r128.npz")["tok:t"].astype(np.float64)
            b = np.load(W.CACHE / th.tag / f"b3/L{L}_E{e}_nb{es[1]}_r128.npz")["tok:t"].astype(np.float64)
            nbid.append(float(np.linalg.norm(a - b, axis=1).mean()))
    rt = [r["ratio_to_token_matched_between_expert"] for r in res]
    out = {"arms": res, "summary": {"ratio_token_matched_median": float(np.median(rt)), "ratio_token_matched_max": float(np.max(rt)),
                                    "ratio_pooled_median": float(np.median([r["ratio_pooled_to_D_between"] for r in res])),
                                    "neighbour_identity_token_displacement_median": float(np.median(nbid))},
           "decision": "pass" if np.median(rt) < 0.5 else "narrow (frozen geometry, already the default)"}
    W.write_json("stage_b3_window.json", out, __file__, EXTRA)


# ====================================================================== B4
def swiglu(x, g, u, d):
    h = g @ x
    return d @ (h / (1 + np.exp(-h)) * (u @ x))


def train_swiglu(seed, d=512, I=1024, steps=300):
    torch.manual_seed(seed)
    teacher = torch.nn.Sequential(torch.nn.Linear(d, 256), torch.nn.Tanh(), torch.nn.Linear(256, d))
    torch.manual_seed(1000 + seed)
    g = torch.nn.Linear(d, I, bias=False); u = torch.nn.Linear(d, I, bias=False); dn = torch.nn.Linear(I, d, bias=False)
    opt = torch.optim.Adam(list(g.parameters()) + list(u.parameters()) + list(dn.parameters()), lr=1e-3)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        x = torch.randn(256, d, generator=gen)
        with torch.no_grad():
            y = teacher(x)
        loss = ((dn(torch.nn.functional.silu(g(x)) * u(x)) - y) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return {"gate": g.weight.detach().numpy().copy(), "up": u.weight.detach().numpy().copy(), "down": dn.weight.detach().numpy().copy(),
            "final_loss": float(loss)}


def train_mlp3(seed, din=256, h=512, dout=64, steps=300):
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(din, h), torch.nn.ReLU(), torch.nn.Linear(h, h), torch.nn.ReLU(), torch.nn.Linear(h, dout))
    teacher = torch.nn.Sequential(torch.nn.Linear(din, 128), torch.nn.Tanh(), torch.nn.Linear(128, dout))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        x = torch.randn(256, din, generator=gen)
        with torch.no_grad():
            y = teacher(x)
        loss = ((net(x) - y) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return {k: v.detach().numpy().copy() for k, v in net.state_dict().items()}


def mlp3_forward(sd, x):
    a = np.maximum(sd["0.weight"] @ x + sd["0.bias"][:, None], 0)
    b = np.maximum(sd["2.weight"] @ a + sd["2.bias"][:, None], 0)
    return sd["4.weight"] @ b + sd["4.bias"][:, None]


def b4(th):
    out = {}
    rng = np.random.default_rng(4)
    z = {"zero": None}
    # (i) SwiGLU, hidden-unit permutation
    nets = [train_swiglu(s) for s in range(4)]
    enc = []
    for s, n in enumerate(nets):
        t = [(r, n[r]) for r in AL.ROLES]
        enc.append(AL.encode_tensors(th, t, {r: None for r in AL.ROLES}, f"b4/swiglu_s{s}", baselines=True))
    perms = []
    for s, n in enumerate(nets):
        p = rng.permutation(n["gate"].shape[0])
        pn = {"gate": n["gate"][p], "up": n["up"][p], "down": n["down"][:, p]}
        x = rng.standard_normal((n["gate"].shape[1], 8))
        y0 = swiglu(x, *(n[r].astype(np.float64) for r in AL.ROLES)); y1 = swiglu(x, *(pn[r].astype(np.float64) for r in AL.ROLES))
        u = AL.encode_tensors(th, [(r, pn[r]) for r in AL.ROLES], {r: None for r in AL.ROLES}, f"b4/swiglu_s{s}_perm", baselines=True)
        perms.append({"seed": s, "function_max_rel_diff": float(np.abs(y1 - y0).max() / np.abs(y0).max()),
                      **{f"theta_{r}": dist(u[f"theta:{r}"], enc[s][f"theta:{r}"]) for r in AL.ROLES},
                      "theta_joint": dist(AL.joint(u), AL.joint(enc[s])), "rp_joint": dist(AL.joint(u, "rp"), AL.joint(enc[s], "rp")),
                      "conv_joint_max_abs_change": float(np.abs(AL.joint(u, "conv") - AL.joint(enc[s], "conv")).max())})
    dbn = {r: AL.pairwise_median([e[f"theta:{r}"] for e in enc]) for r in AL.ROLES}
    dbn["joint"] = AL.pairwise_median([AL.joint(e) for e in enc])
    out["swiglu_hidden_permutation"] = {"arms": perms, "D_between_independent_networks": dbn,
                                        "ratio_joint_median": float(np.median([p["theta_joint"] for p in perms]) / dbn["joint"]),
                                        "rp_D_between": AL.pairwise_median([AL.joint(e, "rp") for e in enc]),
                                        "final_losses": [n["final_loss"] for n in nets]}
    # (ii) 3-layer MLP, compensating permutations of both hidden layers
    m = [train_mlp3(s) for s in range(4)]
    menc = [AL.encode_tensors(th, list(sd.items()), {k: None for k in sd}, f"b4/mlp3_s{s}", baselines=False) for s, sd in enumerate(m)]
    mp = []
    for s, sd in enumerate(m):
        p1 = rng.permutation(512); p2 = rng.permutation(512)
        q = {"0.weight": sd["0.weight"][p1], "0.bias": sd["0.bias"][p1], "2.weight": sd["2.weight"][p2][:, p1],
             "2.bias": sd["2.bias"][p2], "4.weight": sd["4.weight"][:, p2], "4.bias": sd["4.bias"]}
        x = rng.standard_normal((256, 8))
        y0 = mlp3_forward({k: v.astype(np.float64) for k, v in sd.items()}, x)
        y1 = mlp3_forward({k: v.astype(np.float64) for k, v in q.items()}, x)
        u = AL.encode_tensors(th, list(q.items()), {k: None for k in q}, f"b4/mlp3_s{s}_perm", baselines=False)
        pooled = lambda d: np.concatenate([d[f"theta:{k}"] for k in sd])  # noqa: E731
        mp.append({"seed": s, "function_max_rel_diff": float(np.abs(y1 - y0).max() / np.abs(y0).max()),
                   "theta_model_concat": dist(pooled(u), pooled(menc[s]))})
    mdb = AL.pairwise_median([np.concatenate([e[f"theta:{k}"] for k in m[0]]) for e in menc])
    out["mlp3_compensating_permutations"] = {"arms": mp, "D_between_independent_networks": mdb,
                                             "ratio_median": float(np.median([p["theta_model_concat"] for p in mp]) / mdb)}
    # (iii) small MoE: expert order + router rows permuted (function-preserving); per-expert tensors as separate keys
    moe = []
    for s in range(2):
        r = np.random.default_rng(100 + s)
        E, d, I = 4, 256, 256
        router = (r.standard_normal((E, d)) * 0.05).astype(np.float32)
        ex = [{k: (r.standard_normal(sh) * 0.05).astype(np.float32) for k, sh in (("gate", (I, d)), ("up", (I, d)), ("down", (d, I)))} for _ in range(E)]
        def sd_of(order):
            t = [("router.weight", router[order])]
            for slot, i in enumerate(order):
                t += [(f"experts.{slot}.{k}", ex[i][k]) for k in ("gate", "up", "down")]
            return t
        perm = [2, 0, 3, 1]
        x = r.standard_normal((d,))
        def moe_fwd(order):
            logits = router[order].astype(np.float64) @ x
            top = np.argsort(-logits)[:2]
            w = np.exp(logits[top] - logits[top].max()); w /= w.sum()
            return sum(wi * swiglu(x[:, None], *(ex[order[t]][k].astype(np.float64) for k in ("gate", "up", "down")))[:, 0] for wi, t in zip(w, top))
        f0, f1 = moe_fwd([0, 1, 2, 3]), moe_fwd(perm)
        a = AL.encode_tensors(th, sd_of([0, 1, 2, 3]), {k: None for k, _ in sd_of([0, 1, 2, 3])}, f"b4/moe_s{s}", baselines=False)
        b = AL.encode_tensors(th, sd_of(perm), {k: None for k, _ in sd_of(perm)}, f"b4/moe_s{s}_perm", baselines=False)
        per_expert = []
        for slot_b, i in enumerate(perm):
            for k in ("gate", "up", "down"):
                per_expert.append(dist(a[f"theta:experts.{i}.{k}"], b[f"theta:experts.{slot_b}.{k}"]))
        between = AL.pairwise_median([a[f"theta:experts.{i}.gate"] for i in range(E)])
        moe.append({"seed": s, "function_max_abs_diff": float(np.abs(f1 - f0).max()),
                    "per_expert_tensor_displacement_median": float(np.median(per_expert)),
                    "between_expert_gate_distance": between,
                    "ratio": float(np.median(per_expert) / between)})
    out["moe_expert_permutation"] = moe
    # (iv) Qwen4-derived bounded in-memory copies: permute the 512 intermediate units of real experts
    qw = []
    for L in PILOT_LAYERS:
        units = {e: AL.expert_unit(th, L, e) for e in AL.ROSTER_EXPERTS[:6]}
        db = {r: d_between(list(units.values()), r) for r in AL.ROLES}
        db["joint"] = AL.pairwise_median([AL.joint(u) for u in units.values()])
        for e in AL.ROSTER_EXPERTS[:2]:
            arr = {s.role: a for s, a in A.expert(L, e, "bf16")}
            p = np.random.default_rng(1000 * L + e).permutation(512)
            pa = {"gate": arr["gate"][p], "up": arr["up"][p], "down": arr["down"][:, p]}
            x = np.random.default_rng(5).standard_normal((2048, 8))
            y0 = swiglu(x, *(arr[r].astype(np.float64) for r in AL.ROLES)); y1 = swiglu(x, *(pa[r].astype(np.float64) for r in AL.ROLES))
            u = AL.encode_tensors(th, [(r, pa[r]) for r in AL.ROLES], AL.expert_lape_strings("generic", L), f"b4/qwen_L{L}_E{e}_perm")
            qw.append({"layer": L, "expert": e, "function_max_rel_diff": float(np.abs(y1 - y0).max() / np.abs(y0).max()),
                       **{f"ratio_{r}": dist(u[f"theta:{r}"], units[e][f"theta:{r}"]) / db[r] for r in AL.ROLES},
                       "ratio_joint": dist(AL.joint(u), AL.joint(units[e])) / db["joint"],
                       "rp_ratio_joint": dist(AL.joint(u, "rp"), AL.joint(units[e], "rp")) / AL.pairwise_median([AL.joint(x, "rp") for x in units.values()]),
                       "conv_max_abs_change": float(np.abs(AL.joint(u, "conv") - AL.joint(units[e], "conv")).max())})
    out["qwen_expert_intermediate_permutation"] = qw
    # (v) native fused HF layout: gate_up_proj of 4 experts as one (4, 1024, 2048) tensor; permute expert order
    fused = []
    for L in PILOT_LAYERS:
        es = AL.ROSTER_EXPERTS[:4]
        gu = {e: np.concatenate([A.expert(L, e)[0][1], A.expert(L, e)[1][1]], 0) for e in es}
        order0, order1 = es, [es[2], es[0], es[3], es[1]]
        enc0 = th.encode([("gate_up_proj", np.stack([gu[e] for e in order0]))], {"gate_up_proj": th.zero_lape()})
        enc1 = th.encode([("gate_up_proj", np.stack([gu[e] for e in order1]))], {"gate_up_proj": th.zero_lape()})
        def per_expert(enc, order):
            p = enc.token_pos(0); zt = enc.token_latents(0)
            return {e: zt[p[:, 1] == slot].mean(0) for slot, e in enumerate(order)}
        a, b = per_expert(enc0, order0), per_expert(enc1, order1)
        disp = [dist(a[e], b[e]) for e in es]
        between = AL.pairwise_median([a[e] for e in es])
        fused.append({"layer": L, "displacement_median": float(np.median(disp)), "between_expert": between,
                      "ratio": float(np.median(disp) / between),
                      "note": "row position = expert slot in the fused layout; windows align with experts (8192 tokens each)"})
    out["fused_hf_layout_expert_order"] = fused
    qr = [q["ratio_joint"] for q in qw]
    out["decision"] = ("pass" if max(qr) < 0.5 else "narrow" if max(qr) < 1 else "stop")
    out["criterion_max_qwen_ratio_joint"] = max(qr)
    W.write_json("stage_b4_symmetry.json", out, __file__, EXTRA)


# ====================================================================== B5
def b5(th):
    layers = [28, 34]
    precs = ["bf16", "q4", "rq_Q8_0", "rq_Q4_K"]
    U = {(L, e, p): AL.expert_unit(th, L, e, p) for L in layers for e in AL.ROSTER_EXPERTS for p in precs}
    types = {L: {s["role"]: s["ggml_type"] for s in U[(L, AL.ROSTER_EXPERTS[0], "q4")]["slices"]} for L in layers}
    res = {"layers": layers, "precisions": precs, "stock_q4_types": types, "by_precision": {}}
    for p in precs[1:]:
        rows = []
        for L in layers:
            db = {r: d_between([U[(L, e, "bf16")] for e in AL.ROSTER_EXPERTS], r) for r in AL.ROLES}
            dbc = {r: AL.pairwise_median([(U[(L, e, "bf16")][f"conv:{r}"]) for e in AL.ROSTER_EXPERTS]) for r in AL.ROLES}
            for e in AL.ROSTER_EXPERTS:
                for r in AL.ROLES:
                    rows.append({"layer": L, "expert": e, "role": r,
                                 "theta_disp": dist(U[(L, e, p)][f"theta:{r}"], U[(L, e, "bf16")][f"theta:{r}"]),
                                 "theta_ratio": dist(U[(L, e, p)][f"theta:{r}"], U[(L, e, "bf16")][f"theta:{r}"]) / db[r],
                                 "conv_ratio": dist(U[(L, e, p)][f"conv:{r}"], U[(L, e, "bf16")][f"conv:{r}"]) / dbc[r],
                                 "rp_disp": dist(U[(L, e, p)][f"rp:{r}"], U[(L, e, "bf16")][f"rp:{r}"]),
                                 "dvec": (U[(L, e, p)][f"theta:{r}"] - U[(L, e, "bf16")][f"theta:{r}"])})
        # weight relative error (recomputed from the adapter, bounded per expert)
        wcache = {}
        for row in rows:
            k = (row["layer"], row["expert"])
            if k not in wcache:
                wcache = {k: ({s.role: x for s, x in A.expert(*k, "bf16")}, {s.role: x for s, x in A.expert(*k, p)})}
            bf, qq = wcache[k][0][row["role"]], wcache[k][1][row["role"]]
            row["weight_rel_err"] = float(np.linalg.norm(qq - bf) / np.linalg.norm(bf))
        dv = np.array([r.pop("dvec") for r in rows])
        cosm = dv @ dv.T / np.outer(np.linalg.norm(dv, axis=1), np.linalg.norm(dv, axis=1))
        res["by_precision"][p] = {
            "theta_ratio_to_D_between": W.q([r["theta_ratio"] for r in rows], (5, 50, 95)),
            "conv_ratio_to_D_between": W.q([r["conv_ratio"] for r in rows], (5, 50, 95)),
            "weight_rel_err": W.q([r["weight_rel_err"] for r in rows], (5, 50, 95)),
            "spearman_theta_disp_vs_weight_rel_err": W.spearman([r["theta_disp"] for r in rows], [r["weight_rel_err"] for r in rows]),
            "spearman_rp_disp_vs_weight_rel_err": W.spearman([r["rp_disp"] for r in rows], [r["weight_rel_err"] for r in rows]),
            "mean_pairwise_cos_of_displacement_vectors": float(cosm[np.triu_indices(len(dv), 1)].mean()),
            "rows": rows}
    W.write_json("stage_b5_quantization.json", res, __file__, EXTRA)


# ====================================================================== B6
def controls_of(a: np.ndarray, rng) -> dict:
    out = {"gaussian": (rng.standard_normal(a.shape) * a.std() + a.mean()).astype(np.float32),
           "entry_shuffled": rng.permutation(a.ravel()).reshape(a.shape),
           "row_shuffled": a[rng.permutation(a.shape[0])],
           "col_shuffled": a[:, rng.permutation(a.shape[1])]}
    u, s, vt = np.linalg.svd(a.astype(np.float64), full_matrices=False)
    qu, _ = np.linalg.qr(rng.standard_normal((a.shape[0], s.size)))
    qv, _ = np.linalg.qr(rng.standard_normal((a.shape[1], s.size)))
    out["spectrum_preserving"] = ((qu * s) @ qv.T).astype(np.float32)
    return out


def b6(th):
    kinds = ["gaussian", "entry_shuffled", "row_shuffled", "col_shuffled", "spectrum_preserving"]
    real, ctrl = {}, {k: {} for k in kinds}
    for L in PILOT_LAYERS:
        for e in PILOT_EXPERTS:
            real[(L, e)] = AL.expert_unit(th, L, e)
            arr = {s.role: a for s, a in A.expert(L, e, "bf16")}
            rng = np.random.default_rng(10 * L + e)
            cs = {r: controls_of(arr[r], rng) for r in AL.ROLES}
            for k in kinds:
                ctrl[k][(L, e)] = AL.encode_tensors(th, [(r, cs[r][k]) for r in AL.ROLES], AL.expert_lape_strings("generic", L),
                                                    f"b6/L{L}_E{e}_{k}")
    out = {"kinds": kinds, "units": [f"L{L}.E{e}" for L, e in real], "by_kind": {}}
    for k in kinds:
        row = {}
        for feat in ("theta", "conv", "rp"):
            db = np.median([AL.pairwise_median([AL.joint(real[(L, e)], feat) for e in PILOT_EXPERTS]) for L in PILOT_LAYERS])
            disp = [dist(AL.joint(ctrl[k][u], feat), AL.joint(real[u], feat)) for u in real]
            # leave-one-unit-out nearest-centroid real-vs-control discrimination
            units = list(real)
            correct = 0
            for u in units:
                tr = [x for x in units if x != u]
                Xr = np.array([AL.joint(real[x], feat) for x in tr]); Xc = np.array([AL.joint(ctrl[k][x], feat) for x in tr])
                mu = np.vstack([Xr, Xc]).mean(0); sd = np.vstack([Xr, Xc]).std(0) + 1e-12
                cr, cc = ((Xr - mu) / sd).mean(0), ((Xc - mu) / sd).mean(0)
                for z, lab in ((AL.joint(real[u], feat), 0), (AL.joint(ctrl[k][u], feat), 1)):
                    zz = (z - mu) / sd
                    correct += int((np.linalg.norm(zz - cc) < np.linalg.norm(zz - cr)) == bool(lab))
            row[feat] = {"displacement_ratio_to_D_between": float(np.median(disp) / db), "loo_real_vs_control_acc": correct / (2 * len(units))}
        out["by_kind"][k] = row
    W.write_json("stage_b6_controls.json", out, __file__, EXTRA)


if __name__ == "__main__":
    if sys.argv[1] == "b1child":
        b1child(sys.argv[2])
        sys.exit(0)
    th = TR.Theta("200M")
    {"b1": b1, "b2": b2, "b3": b3, "b4": b4, "b5": b5, "b6": b6}[sys.argv[1]](th)
