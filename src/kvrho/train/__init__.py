"""E2 trainer: nanoGPT with Llama-style blocks (RoPE, RMSNorm, SwiGLU).

Flags: qk_norm in {none, per_head, per_head_fixed}, logit_softcap (float or None), lr, seed.
FlexAttention (score_mod) in every arm so kernels match across arms. Resumable checkpoints
(spot instances) and log-spaced checkpoint saves for the E1 census of our own models.
TODO: model.py, train.py, data_prep.py (FineWeb-Edu -> uint16 shards, GPT-2 tokenizer).
"""
