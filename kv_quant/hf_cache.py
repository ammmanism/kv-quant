"""HF ``Cache`` adapter applying kv-quant quantization to post-RoPE K/V."""

from __future__ import annotations

import torch
from transformers.cache_utils import DynamicCache

from kv_quant.config import QuantConfig
from kv_quant.hadamard import fast_walsh_hadamard, inverse_fast_walsh_hadamard
from kv_quant.quantizer import dequantize_group, quantize_group


def roundtrip(x: torch.Tensor, bits: int, scheme: str, group_size: int) -> torch.Tensor:
    """Quantize/dequantize the last dimension in groups; same shape out."""
    if bits == 16:
        return x
    dim = x.shape[-1]
    flat = x.reshape(-1, dim)
    out = torch.empty_like(flat)
    for row in range(flat.shape[0]):
        for start in range(0, dim, group_size):
            chunk = flat[row, start : start + group_size]
            packed, params = quantize_group(chunk, bits, scheme)  # type: ignore[arg-type]
            out[row, start : start + len(chunk)] = dequantize_group(
                packed,
                params,
                bits,
                scheme,  # type: ignore[arg-type]
            )
    return out.reshape_as(x)


class KVQuantCache(DynamicCache):
    """DynamicCache that round-trips post-RoPE K/V through the kv-quant codec.

    ``update()`` receives K/V after RoPE. The first ``sink_tokens`` positions
    stay FP16. With ``use_hadamard``, K is rotated into the seeded
    Walsh-Hadamard basis before quantization and rotated back afterwards, so
    attention still runs in the model's original basis (Q is untouched).
    """

    def __init__(self, quant_config: QuantConfig):
        super().__init__()
        self.quant_config = quant_config

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        *args: object,
        **kwargs: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        keys, values = super().update(key_states, value_states, layer_idx, *args, **kwargs)
        cfg = self.quant_config
        end = keys.shape[-2]
        start = end - key_states.shape[-2]
        lo = max(start, min(cfg.sink_tokens, end))
        if lo >= end:
            return keys, values

        k = keys[:, :, lo:end, :]
        v = values[:, :, lo:end, :]
        scope = "none"
        if cfg.use_hadamard:
            scope = cfg.resolve_hadamard_scope(k.shape[-1])
            k = fast_walsh_hadamard(
                k, scope=scope, rotary_dim=cfg.rotary_dim, seed=cfg.hadamard_seed
            )
        k = roundtrip(k, cfg.k_bits, cfg.k_scheme, cfg.group_size)
        v = roundtrip(v, cfg.v_bits, cfg.v_scheme, cfg.group_size)
        if cfg.use_hadamard:
            k = inverse_fast_walsh_hadamard(
                k, scope=scope, rotary_dim=cfg.rotary_dim, seed=cfg.hadamard_seed
            )
        keys[:, :, lo:end, :] = k
        values[:, :, lo:end, :] = v
        return keys, values
