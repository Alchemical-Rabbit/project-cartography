# external_checkpoint: bounded comparison with two published Qwen4-35B-A3B GGUF releases

This is an exploratory addendum to Project Cartography. It compares two published GGUF releases with our immutable stock checkpoint:

- DavidAU's "Turbo Brilliance V2.0 200x NEO" release;
- ISTA-DASLab's GSQ-RCO release, from which DavidAU's GSQ files are derived.

- **Findings:** [REPORT.md](REPORT.md); machine-readable [results/findings.json](results/findings.json)
- **Proposed studies (not run):** [PROPOSALS.md](PROPOSALS.md), [proposals.json](proposals.json)

## Restrictions honoured
- CPU only, with `CUDA_VISIBLE_DEVICES=''`. No inference and no model load. The only native binaries used are `llama-tokenize` (vocab-only) and `test-chat-template` (no weights). The runtime's `ggml_quantize_chunk` was called through ctypes on our BF16 values.
- Our checkpoints, project-vivisection, project-mri, the audit and computational-assays were only read. No validation panels were generated, and no sealed population was touched.
- External bytes come from the two pinned Hub revisions, through bounded HTTP range reads (3,942 requests, 104.9 MB). They are logged with SHA-256 in `external/fetch_log.jsonl` and kept in `external/`, which is git-ignored.
- Downloaded templates and scripts were treated as untrusted data.
  - Templates were rendered only by sandboxed engines, each in a resource-limited subprocess.
  - Python ran with `-I`.
  - No downloaded code was executed; DASLab's `patch_mtp.py` was read as text.

## Reproduce
```sh
external_checkpoint/run_all.sh     # from the repository root; range reads are cached in external/
```
- `XC_SANDBOX_PYTHON` names an interpreter with Jinja2 for the cross-check renderer. The default is `~/miniconda3/bin/python3`.
- Every `results/*.json` carries a provenance block with the script and module hashes, the llama.cpp commit and the pinned Hub revisions.
