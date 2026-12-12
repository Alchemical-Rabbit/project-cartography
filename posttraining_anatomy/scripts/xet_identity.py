"""Xet content-addressed chunk identity between a derivative file and its stock counterpart (no payload transfer).

Hugging Face stores these repositories in Xet content-addressed storage. The CAS reconstruction plan of a file
(GET {cas}/v1/reconstructions/{xetHash}; the plan every HF download client uses to assemble the file) is an
ordered list of terms (xorb hash X, chunk index range [a, b), unpacked length). A xorb hash is a cryptographic
Merkle hash over its chunks, so a term determines its bytes: chunks a..b-1 of xorb X, concatenated.

Identity rule (sufficient, never necessary). For a derivative term t = (X, [a, b)) at file bytes [s, e) and a
stock term u = (X, [a', b')) at [s', e'):
  A  a' == a and b' >= b   ->  D[s:e) == S[s' : s' + (e - s))
  B  b' == b and a' <= a   ->  D[s:e) == S[e' - (e - s) : e')
  C  any other overlap of chunk ranges (c0 = max(a, a'), c1 = min(b, b')): intra-term byte offsets are unknown, so
     each unknown chunk-boundary position is hypothesized from the tensor alignment and confirmed by a single-byte
     range reconstruction query (the plan then states that the byte begins chunk c0 / c1 of X with offset 0) on the
     file concerned. Unconfirmed overlaps are not used; their bytes fall back to direct byte comparison. A tensor byte range
is credited only where an identity interval maps it onto the stock tensor's own byte range (same offset).
Non-shared xorbs prove nothing: identical content uploaded without deduplication lands in new xorbs (Stage A shows
this for ThinkingCap shards that are whole-file SHA-256-identical to stock), so "not shared" is never "changed".

Trust assumption: the CAS reconstruction plan is the one served to every downloader of the pinned revision, the
same provider trust as the LFS SHA-256 values. Stage C validates the rule against direct byte comparison.
Response bodies are cached without the presigned fetch URLs.
"""
from __future__ import annotations

import json
import time
import urllib.request
from collections import defaultdict

import pa_common as P

XET_DIR = P.EXTERNAL / "xet"
_TOK: dict[str, dict] = {}


def token(key: str) -> dict:
    t = _TOK.get(key)
    if t and t["exp"] - time.time() > 120:
        return t
    repo, rev = P.ALL_KEYS[key]
    t = P.api_json(f"https://huggingface.co/api/models/{repo}/xet-read-token/{rev}")
    _TOK[key] = t
    return t


def reconstruction(key: str, xet_hash: str, rng: tuple[int, int] | None = None) -> dict:
    """Terms of the whole file (rng None) or of an inclusive byte range. Cached; logged as kind 'xet_meta'."""
    sfx = "" if rng is None else f"_{rng[0]}_{rng[1]}"
    path = XET_DIR / key / f"{xet_hash}{sfx}.json"
    if path.exists():
        return json.loads(path.read_text())
    for attempt in range(5):
        t = token(key)
        h = {**P.UA, "Authorization": f"Bearer {t['accessToken']}"}
        if rng is not None:
            h["Range"] = f"bytes={rng[0]}-{rng[1]}"
        try:
            with urllib.request.urlopen(urllib.request.Request(f"{t['casUrl']}/v1/reconstructions/{xet_hash}", headers=h),
                                        timeout=120) as r:
                raw = r.read()
            break
        except Exception:
            if attempt == 4:
                raise
            _TOK.pop(key, None)
            time.sleep(3 * (attempt + 1))
    R = json.loads(raw)
    out = {"xet_hash": xet_hash, "range": list(rng) if rng else None,
           "offset_into_first_range": R.get("offset_into_first_range", 0), "terms": R["terms"]}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out))
    with open(P.LEDGER, "a") as f:
        f.write(json.dumps({"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "key": key, "repo": P.ALL_KEYS[key][0],
                            "rev": P.ALL_KEYS[key][1], "path": f"xet:{xet_hash}", "range": list(rng) if rng else None,
                            "bytes": len(raw), "kind": "xet_meta", "label": None, "stage": "A"}) + "\n")
    return out


def segments(R: dict) -> list[tuple[int, int, str, int, int]]:
    """(file_start, file_end, xorb, chunk_start, chunk_end) for a whole-file reconstruction."""
    assert R["range"] is None and R["offset_into_first_range"] == 0
    out, p = [], 0
    for t in R["terms"]:
        n = t["unpacked_length"]
        out.append((p, p + n, t["hash"], t["range"]["start"], t["range"]["end"]))
        p += n
    return out


def identity_intervals(D: list, S: list) -> tuple[list[tuple[int, int, int]], dict]:
    """Proven byte identities (d0, d1, s0): D[d0:d1] == S[s0:s0+d1-d0]. Also counts of unresolved shared-xorb overlaps."""
    idx = defaultdict(list)
    for s in S:
        idx[s[2]].append(s)
    out, unresolved, unresolved_bytes = [], 0, 0
    for d0, d1, X, a, b in D:
        hit = False
        for s0, s1, _, a2, b2 in idx.get(X, ()):
            if a2 == a and b2 >= b:
                out.append((d0, d1, s0))
                hit = True
            elif b2 == b and a2 <= a:
                out.append((d0, d1, s1 - (d1 - d0)))
                hit = True
        if not hit and any(a2 < b and a < b2 for _, _, _, a2, b2 in idx.get(X, ())):
            unresolved += 1
            unresolved_bytes += d1 - d0
    return out, {"unresolved_shared_xorb_terms": unresolved, "unresolved_shared_xorb_bytes": unresolved_bytes}


def chunk_starts_at(key: str, xet_hash: str, p: int, xorb: str, chunk: int) -> bool:
    """True iff, in this file's reconstruction plan, byte p is the first byte of chunk `chunk` of xorb `xorb`."""
    R = reconstruction(key, xet_hash, (p, p))
    t = R["terms"][0]
    return t["hash"] == xorb and t["range"]["start"] == chunk and R["offset_into_first_range"] == 0


def resolve_overlaps(d_key: str, d_hash: str, D: list, s_hash: str, S: list, off_at, workers: int = 4, s_key: str = "stock") -> tuple[list, dict]:
    """Rule C (verified): for a derivative term and a stock term sharing xorb X with overlapping chunk range
    [c0, c1) that rules A/B do not cover, hypothesize the unknown chunk-boundary byte positions from the tensor
    alignment (stock_pos = deriv_pos + off_at(deriv_pos)) and confirm every hypothesized boundary with a single-byte
    range reconstruction query on the file concerned. Only fully confirmed overlaps yield identities
    D[ds:de) == S[ss:se) (both are chunks c0..c1-1 of X)."""
    from concurrent.futures import ThreadPoolExecutor
    idx = defaultdict(list)
    for s in S:
        idx[s[2]].append(s)
    jobs = []
    for d0, d1, Xh, a, b in D:
        cands = idx.get(Xh, ())
        if any((a2 == a and b2 >= b) or (b2 == b and a2 <= a) for _, _, _, a2, b2 in cands):
            continue
        for s0, s1, _, a2, b2 in cands:
            if a2 < b and a < b2:
                jobs.append((d0, d1, Xh, a, b, s0, s1, a2, b2))

    def one(j):
        d0, d1, Xh, a, b, s0, s1, a2, b2 = j
        c0, c1 = max(a, a2), min(b, b2)
        off = off_at(d0)
        ds = d0 if c0 == a else s0 - off
        ss = s0 if c0 == a2 else d0 + off
        checks = []
        if c0 != a:
            checks.append((d_key, d_hash, ds, c0))
        if c0 != a2:
            checks.append((s_key, s_hash, ss, c0))
        de = d1 if c1 == b else None
        se = s1 if c1 == b2 else None
        if de is None:
            de = se - off if se is not None else None
        if se is None and de is not None:
            se = de + off
        if de is None or se is None:
            return None
        if c1 != b:
            checks.append((d_key, d_hash, de, c1))
        if c1 != b2:
            checks.append((s_key, s_hash, se, c1))
        if not (d0 <= ds < de <= d1 and s0 <= ss < se <= s1 and de - ds == se - ss):
            return None
        for key, h, p, c in checks:
            if not chunk_starts_at(key, h, p, Xh, c):
                return None
        return (ds, de, ss)

    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(one, jobs))
    got = [r for r in res if r is not None]
    return got, {"rule_c_candidate_overlaps": len(jobs), "rule_c_confirmed": len(got),
                 "rule_c_confirmed_bytes": sum(r[1] - r[0] for r in got)}


def coverage(intervals: list, d_lo: int, d_hi: int, s_lo: int) -> tuple[int, list[tuple[int, int]]]:
    """Bytes of D[d_lo:d_hi) proven equal to S[s_lo : s_lo + (d_hi - d_lo)) and the uncovered D sub-ranges."""
    off = s_lo - d_lo
    cov = sorted((max(d0, d_lo), min(d1, d_hi)) for d0, d1, s0 in intervals if s0 - d0 == off and d0 < d_hi and d1 > d_lo)
    merged: list[list[int]] = []
    for a, b in cov:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    gaps, p = [], d_lo
    for a, b in merged:
        if a > p:
            gaps.append((p, a))
        p = max(p, b)
    if p < d_hi:
        gaps.append((p, d_hi))
    return sum(b - a for a, b in merged), gaps
