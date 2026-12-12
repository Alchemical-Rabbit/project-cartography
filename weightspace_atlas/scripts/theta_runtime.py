"""Deterministic, offline Theta runtime built only from the vendored, reviewed core.

Representation contract, as implemented by upstream c9470aa (verified in stage_a_contract.py):
* A "state dict" is an ordered list of (key, tensor). Each floating tensor is reshaped to
  (shape[0], -1) (1-D tensors -> (1, n)). Rows wider than 2 values are split row by row into
  256-value tokens, the last token of each row zero-padded ("wide"). Tensors with <= 2 columns
  are flattened and packed into 256-value tokens ("packed").
* Tokens of successive tensors are concatenated in state-dict order and cut into windows of
  2048 tokens; the last window is zero-padded. Windows therefore CAN span tensor boundaries.
* Each token carries (layer=tensor index, row, col-chunk). Only (row, col) enter the sinusoidal
  position code; tensor identity enters only through that tensor's LAPE vector (512-d prefix of a
  Qwen3-Embedding-8B embedding of "name: <key>, shape: <shape>"), concatenated to the position
  code. There is no attention mask: padding tokens and padded columns are attended to.
* Encoder output per token is the posterior mean (sampler.fc_mean); no sampling occurs.
* Weights are not normalized before encoding (training standardized per batch only in the loss).

Nothing here downloads anything. Model and LAPE store are read from external/hf/<size>/.
"""
from __future__ import annotations

import sys
from pathlib import Path

import json
import time
from collections import OrderedDict
from dataclasses import dataclass
from functools import cached_property

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wsa_common as W  # noqa: E402

import torch  # noqa: E402  (after wsa_common: CUDA_VISIBLE_DEVICES='' unless WSA_DEVICE=cuda)
if W.DEVICE == "cuda":
    # Initialize CUDA now: Cartography II's xc_common (imported later via gguf_adapter) blanks
    # CUDA_VISIBLE_DEVICES at import; CUDA reads it only at initialization.
    torch.cuda.init()
    assert torch.cuda.is_available(), "WSA_DEVICE=cuda but no CUDA device"
from safetensors import safe_open  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

from theta_core.model.autoencoder import ThetaAutoEncoder  # noqa: E402
from theta_core.prompt import attach_signals  # noqa: E402
from theta_core.tokenizer import ThetaTokenizer  # noqa: E402
from theta_core.windowing import Window, make_windows  # noqa: E402

torch.set_num_threads(W.THREADS)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:  # already set in this process
    pass

CHECKPOINTS = {
    "200M": {"repo": "weightspacelabs/theta-200M", "revision": "1ca50ef01360affdefa2f704371f9d51ba7291d8",
             "d_model": 1024, "num_layers": 8,
             "model_sha256": "b0cf54a408762e83673edb3308c3c2f752a840911eecf8090d5d78cdd1c12bbc"},
    "1B": {"repo": "weightspacelabs/theta-1B", "revision": "93e53379c0107bf235c4e0d9e543004cc3cc3694",
           "d_model": 1536, "num_layers": 16,
           "model_sha256": "2ca23496ba17618cb3cc18fe59cbd0c42d2026b8f41133be8bcf09f6f1f17180"},
    "3B": {"repo": "weightspacelabs/theta-3B", "revision": "c77103ee498173e4edc96278fc4fcf2957be4cb4",
           "d_model": 3072, "num_layers": 14,
           "model_sha256": "648278f7303f30085f74d9a8131416c2c0d782ba0c32cb8c626ab05d648dce8b"},
}
LAPE_SHA256 = {"preprocessing/lape.safetensors": "cec11468762c75ee42fb50ecc1a275e3705b546671613ec472113d44dc173178",
               "preprocessing/lape_index.json": "b654ac413a57ae8324119bc1677ed066efb83c6dc8bc9f43325d25a91784d535"}
WINDOW = 2048
TOKEN = 256
SIGNAL_DIMS = {"description": 512, "lape": 512}


def model_config(d_model: int, num_layers: int) -> tuple[dict, dict, dict]:
    """Verbatim re-creation of upstream configuration.py ThetaConfig.model / .signals / .signal_dims."""
    transformer = {"adaln_every_n_layers": 1, "d_model": d_model, "nhead": d_model // 128,
                   "num_layers": num_layers, "pos_columns": [1, 2]}
    model = {"condition_dim": 128, "encoder": transformer, "decoder": {**transformer, "output_dim": 256},
             "input_dim": 256, "latent_dim": 128, "sampler": {"prior": "NormalGaussian"}}
    signals = {"description": {"conditioning": {"adaln": ["decoder"]}, "dropout": 0.1},
               "lape": {"conditioning": {"position_encoding_concat": ["encoder", "decoder"]}, "dropout": 0.0}}
    return model, signals, dict(SIGNAL_DIMS)


@dataclass
class Encoded:
    latents: np.ndarray        # [n_windows, 2048, 128] float32, posterior means (padding included)
    valid: np.ndarray          # [n_windows, 2048] bool: token carries >= 1 real value
    pos: np.ndarray            # [n_windows, 2048, 3] int32: (tensor index, row, col-chunk)
    nvals: np.ndarray          # [n_windows, 2048] int: number of real values in the token
    keys: list[str]
    seconds: float

    def token_latents(self, tensor_index: int | None = None) -> np.ndarray:
        """Valid token latents in state-dict token order, optionally of one tensor."""
        m = self.valid.copy()
        if tensor_index is not None:
            m &= self.pos[..., 0] == tensor_index
        return self.latents[m]

    def token_pos(self, tensor_index: int | None = None) -> np.ndarray:
        m = self.valid.copy()
        if tensor_index is not None:
            m &= self.pos[..., 0] == tensor_index
        return self.pos[m]

    def pooled(self, tensor_index: int | None = None) -> np.ndarray:
        """Upstream model-embedding rule (notebooks/embed.ipynb): mean of valid token latents."""
        return self.token_latents(tensor_index).mean(0)


class Theta:
    def __init__(self, size: str = "200M"):
        self.size = size
        self.meta = CHECKPOINTS[size]
        self.dir = W.EXTERNAL / "hf" / f"theta-{size}"
        self.lape_dir = W.EXTERNAL / "hf" / "theta-200M" / "preprocessing"   # identical bytes in all sizes
        model, signals, dims = model_config(self.meta["d_model"], self.meta["num_layers"])
        torch.manual_seed(0)      # construction-time init is fully overwritten by the strict load below
        self.ae = ThetaAutoEncoder.from_config(model, signals, dims)
        sd = load_file(str(self.dir / "model" / "model.safetensors"))
        sd = {k.removeprefix("autoencoder."): v for k, v in sd.items()}
        missing, unexpected = self.ae.load_state_dict(sd, strict=True)
        assert not missing and not unexpected
        self.ae.eval().requires_grad_(False)
        self.device = torch.device(W.DEVICE)
        if self.device.type == "cuda":                    # strict fp32: no TF32 anywhere; deterministic kernels
            torch.set_float32_matmul_precision("highest")
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.use_deterministic_algorithms(True)
            self.ae.to(self.device)
        self.tag = size if self.device.type == "cpu" else f"{size}-{self.device.type}"   # cache namespace
        self.tokenizer = ThetaTokenizer()
        self.n_params = sum(p.numel() for p in self.ae.parameters())

    # ------------------------------------------------------------------ LAPE
    @cached_property
    def lape_index(self) -> dict[str, int]:
        rows = json.loads((self.lape_dir / "lape_index.json").read_text())
        return {t: i for i, t in enumerate(rows)}

    def lape_vector(self, text: str) -> torch.Tensor:
        """Store vector for an exact store string ("name: <key>, shape: <shape>")."""
        row = self.lape_index[text]
        with safe_open(str(self.lape_dir / "lape.safetensors"), framework="pt") as f:
            return f.get_slice("embeddings")[row:row + 1][0].clone()

    @staticmethod
    def zero_lape() -> torch.Tensor:
        return torch.zeros(SIGNAL_DIMS["lape"])

    # ------------------------------------------------------------------ windows
    def windows(self, tensors: list[tuple[str, np.ndarray | torch.Tensor]],
                lape: dict[str, torch.Tensor]) -> tuple[list[Window], OrderedDict]:
        sd = OrderedDict((k, torch.as_tensor(np.ascontiguousarray(v, dtype=np.float32))) for k, v in tensors)
        wins = make_windows(sd, self.tokenizer, window_size=WINDOW)
        attach_signals(wins, {"description": torch.zeros(SIGNAL_DIMS["description"]), "lape": lape},
                       sd, self.tokenizer, SIGNAL_DIMS)
        return wins, sd

    # ------------------------------------------------------------------ encode / decode
    @torch.inference_mode()
    def encode(self, tensors, lape: dict[str, torch.Tensor], batch_size: int = 1) -> Encoded:
        wins, sd = self.windows(tensors, lape)
        t0 = time.time()
        z = self.ae.batch_encode([w.tokens for w in wins], [w.pos for w in wins],
                                 batch_size=batch_size, signals=[w.signals for w in wins])
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        sec = time.time() - t0
        lat = torch.stack([t.cpu() for t in z]).float().numpy()
        valid = torch.stack([w.mask.any(-1) for w in wins]).numpy()
        nvals = torch.stack([w.mask.sum(-1) for w in wins]).numpy()
        pos = torch.stack([w.pos for w in wins]).numpy().astype(np.int32)
        return Encoded(lat, valid, pos, nvals, list(sd.keys()), sec)

    @torch.inference_mode()
    def decode(self, enc: Encoded, tensors, lape: dict[str, torch.Tensor], batch_size: int = 8,
               latents: np.ndarray | None = None) -> tuple[list[np.ndarray], float]:
        """Decode posterior means (or supplied latents) with the learned null description.
        Returns reconstructed tensors in the original (reshaped-2D) layout and seconds."""
        wins, sd = self.windows(tensors, lape)
        lat = torch.as_tensor(enc.latents if latents is None else latents, dtype=torch.float32)
        t0 = time.time()
        out = self.ae.batch_decode(lat, torch.stack([w.pos for w in wins]),
                                   batch_size=batch_size,
                                   signals={n: torch.stack([w.signals[n] for w in wins]) for n in wins[0].signals})
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        sec = time.time() - t0
        rec = []
        out = out.float().cpu()
        for ti, (k, v) in enumerate(sd.items()):
            flat2d = v.reshape(1 if v.ndim <= 1 else v.shape[0], -1)
            recon = torch.zeros_like(flat2d)
            m = torch.stack([w.mask for w in wins])                      # [nw, 2048, 256]
            p = torch.stack([w.pos for w in wins])                       # [nw, 2048, 3]
            sel = m.any(-1) & (p[..., 0] == ti)
            toks, msk, pp = out[sel], m[sel], p[sel]
            if flat2d.shape[1] <= 2:                                    # packed
                vals = toks[msk]
                recon = vals[: flat2d.numel()].reshape(flat2d.shape)
            else:
                width = flat2d.shape[1]
                tpr = -(-width // TOKEN)
                buf = torch.zeros(flat2d.shape[0], tpr, TOKEN)
                buf[pp[:, 1].long(), pp[:, 2].long()] = toks
                recon = buf.reshape(flat2d.shape[0], tpr * TOKEN)[:, :width]
            rec.append(recon.numpy())
        return rec, sec


def recon_metrics(orig: np.ndarray, rec: np.ndarray) -> dict:
    o = np.asarray(orig, dtype=np.float64).ravel()
    r = np.asarray(rec, dtype=np.float64).ravel()
    err = r - o
    return {"rel_err": float(np.linalg.norm(err) / (np.linalg.norm(o) + 1e-30)),
            "cos": float(o @ r / (np.linalg.norm(o) * np.linalg.norm(r) + 1e-30)),
            "r2": float(1 - err @ err / (((o - o.mean()) ** 2).sum() + 1e-30)),
            "rms_orig": float(np.sqrt(np.mean(o ** 2))), "rms_rec": float(np.sqrt(np.mean(r ** 2)))}
