# Vendored Theta core

Source: https://github.com/weightspacelabs/theta at commit `c9470aa79ac184383f16e84f5997c61d884c8668` (MIT, LICENSE copied).

Every file below was read in full before any execution. The bytes are identical to upstream (sha256 equal). The only added file is `theta_core/__init__.py` (a docstring), which replaces upstream's `theta/__init__.py`. Upstream's `__init__` imports transformers and diffusers, registers AutoModel classes, and its `from_pretrained` paths call `hf_hub_download`. None of that is used. Not vendored: `configuration.py`, `modeling.py` and `pipeline_weight_space.py` (Hub/transformers/diffusers wrappers). `scripts/theta_runtime.py` re-creates the model-config dictionary of `configuration.py:ThetaConfig.model/signals/signal_dims` verbatim and the window preparation of `pipeline_weight_space.py:prepare_state`.

| vendored path | upstream path | sha256 |
|---|---|---|
| theta_core/tokenizer.py | src/theta/tokenizer.py | `b5500466502eb8691ea34357bafb6da3812c78a5ddf9b2fae00ec4c1bfaa998c` |
| theta_core/windowing.py | src/theta/windowing.py | `547384dec00fb947a4b6be29392089b7db239323e1729ebca9430d69e44be07d` |
| theta_core/prompt.py | src/theta/prompt.py | `dd540a024f46761b64a4282e516c9009d73b02b031ff29dc86ee598a336fcf2d` |
| theta_core/lape.py | src/theta/lape.py | `46190bc89de48f5652969455ed5576fb031ead733664bc0e9166223e9c2a51d0` |
| theta_core/model/__init__.py | src/theta/model/__init__.py | `00cbda81e2df28894918421c6d61c36af73fb40e51253586ba754040d2707fbd` |
| theta_core/model/autoencoder.py | src/theta/model/autoencoder.py | `55f8262f37725b5412fa5795e23dd84abf8e0c2f24b0c0db5c537668599394bd` |
| theta_core/model/conditioning.py | src/theta/model/conditioning.py | `3e40a8fca2abc74da1608191af6dc8ad94921b0f910db02ff44c48b8ecefee64` |
| theta_core/model/gpt_transformer.py | src/theta/model/gpt_transformer.py | `bee71c3f4b1e4b602816536414740eea12ed8ea6618f8977f06988e4d77cbb7a` |
| theta_core/model/position.py | src/theta/model/position.py | `87cc72d87f6e72da4937c8d4e6243dbfb48c128e977beb9add3e73c26f50335e` |
| theta_core/model/sampler.py | src/theta/model/sampler.py | `447422afc1a3282e753db99b85a8b13957ecb219677c779b247752f04b60802b` |
| theta_core/model/transformer.py | src/theta/model/transformer.py | `f00d10d840eb21b2145c32c99cf99059d88371afb3b229b1160a46cd0b32030a` |
