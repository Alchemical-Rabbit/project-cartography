"""Priority 1/5 — anatomy of the native hybrid state (llama_state_get_data blobs), read-only.

For representative Phase IV-VI snapshots: exact byte accounting per component, structural invariants
(contiguous positions, single sequence, M-RoPE ext = (pos, pos), recurrent cell at the last position,
indexer cells identical to attention cells), the <|endoftext|> Engram reset token across every archived
stream, and the per-component sizes a state-swap or split-prefill splice must carry.

Output: results/state_anatomy.json
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import carto_common as C  # noqa: E402
import native_state as N  # noqa: E402

REPS = ["phase4/A2-s5101-p1.llama", "phase4/A2-s5101-p512.llama", "phase5/D1-s7101-p1024.llama",
        "phase5/D1-s7101-p2048.llama", "phase6/primed/" + sorted(p.name for p in (C.SNAP / "phase6" / "primed").glob("*.llama"))[0]]


def main():
    out = {"representatives": [], "archive": {}}
    for rel in REPS:
        st = N.parse(str(C.SNAP / rel))
        cb = st.component_bytes()
        pos = st.attn.pos
        ext = st.attn.ext
        inv = {
            "positions_contiguous_from_0": bool(np.array_equal(pos, np.arange(len(pos)))),
            "mrope_ext_equals_pos": bool(np.array_equal(ext[:, 0], pos) and np.array_equal(ext[:, 1], pos)),
            "recurrent_cells": int(st.rec.cell_count), "recurrent_cell_pos": int(st.rec.pos[0]) if len(st.rec.pos) else None,
            "recurrent_pos_is_last": bool(len(st.rec.pos) and st.rec.pos[0] == pos[-1]),
            "indexer_cells_equal_attention_cells": bool(st.idx is not None and np.array_equal(st.idx.pos, pos)),
            "engram_history_shape": list(st.ple_history().shape),
        }
        out["representatives"].append({"snapshot": rel, "bytes": st.size, "cells": len(pos),
                                       "component_bytes": cb, "invariants": inv,
                                       "per_cell_bytes": {"attn_k": cb["attn_k"] // len(pos), "attn_v": cb["attn_v"] // len(pos),
                                                          "indexer_k": cb["indexer_k"] // len(pos)},
                                       "fixed_bytes": {"gdn_conv": cb["gdn_conv"], "gdn_state": cb["gdn_state"],
                                                       "engram_conv_history": cb["engram_conv_history"]}})
        print(rel, st.size, len(pos), cb, inv)
    # archive-wide token checks (light reader)
    n_files = n_tok = eot = 0
    noncontig = 0
    for d in ("phase4", "phase5", "phase6/primed"):
        for f in sorted((C.SNAP / d).glob("*.llama")):
            r = N.read_light(str(f))
            n_files += 1
            n_tok += len(r["tokens"])
            eot += int(np.sum(r["tokens"] == 248044))
            noncontig += int(not np.array_equal(r["pos"], np.arange(len(r["pos"]))))
    out["archive"] = {"files": n_files, "cells": n_tok, "endoftext_248044_cells": eot, "noncontiguous_files": noncontig}
    print(out["archive"])
    C.write_json(C.RESULTS / "state_anatomy.json", out, __file__)


if __name__ == "__main__":
    main()
