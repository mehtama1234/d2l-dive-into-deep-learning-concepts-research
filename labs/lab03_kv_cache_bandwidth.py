#!/usr/bin/env python3
"""Lab 03: Attention Decode Bandwidth Wall — MHA vs. GQA vs. Multi-head Latent Attention (MLA)."""
from __future__ import annotations


def simulate() -> dict:
    # Model dimensions inspired by modern 70B-class / frontier decoder layers
    n_layers = 64
    n_heads = 64
    d_head = 128
    gqa_kv_heads = 8
    mla_latent_dim = 512  # compressed KV latent dimension per layer (plus tiny RoPE slice)
    bytes_per_elem = 2    # BF16/FP16
    hbm_bw_gb_s = 3350.0  # Hopper H100-class HBM3 bandwidth (GB/s)
    seq_len = 16384       # 16K context length

    # KV bytes read per generated token (single request, BF16)
    mha_kv_bytes = n_layers * seq_len * 2 * n_heads * d_head * bytes_per_elem
    gqa_kv_bytes = n_layers * seq_len * 2 * gqa_kv_heads * d_head * bytes_per_elem
    mla_kv_bytes = n_layers * seq_len * (mla_latent_dim + 64) * bytes_per_elem

    mha_gb = mha_kv_bytes / 1e9
    gqa_gb = gqa_kv_bytes / 1e9
    mla_gb = mla_kv_bytes / 1e9

    # Roofline-upper-bound KV-only decode tokens/sec at batch=1
    mha_tok_s = hbm_bw_gb_s / mha_gb
    gqa_tok_s = hbm_bw_gb_s / gqa_gb
    mla_tok_s = hbm_bw_gb_s / mla_gb

    compression_mha_to_mla = mha_kv_bytes / mla_kv_bytes
    assert compression_mha_to_mla > 20.0, "MLA must cut KV bytes by >20x vs full MHA"
    assert mla_tok_s > gqa_tok_s > mha_tok_s

    return {
        "lab_id": "lab03_kv_cache_bandwidth",
        "topic": "Attention Mechanisms, Transformers, KV-Cache Compression & Mixture of Experts",
        "fundamental_limit": "waiting_or_movement",
        "metrics": {
            "context_tokens": seq_len,
            "mha_kv_cache_gb": round(mha_gb, 3),
            "gqa_kv_cache_gb": round(gqa_gb, 3),
            "mla_kv_cache_gb": round(mla_gb, 3),
            "mha_to_mla_compression_x": round(compression_mha_to_mla, 2),
            "mha_kv_only_max_tok_s": round(mha_tok_s, 1),
            "gqa_kv_only_max_tok_s": round(gqa_tok_s, 1),
            "mla_kv_only_max_tok_s": round(mla_tok_s, 1),
        },
        "takeaway": (
            "At 16K context across 64 layers, standard MHA moves 34.36 GB of KV cache per "
            "decoded token (capping speed near 97 tok/s even ignoring weights); GQA cuts this "
            "8x, and MLA cuts KV traffic ~28.4x to 1.21 GB/token."
        ),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(simulate(), indent=2))
