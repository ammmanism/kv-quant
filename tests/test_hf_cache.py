"""Tests for the HF Cache adapter (real post-RoPE quantized forward)."""

import pytest
import torch
from kv_quant.config import QuantConfig
from kv_quant.hadamard import fast_walsh_hadamard, inverse_fast_walsh_hadamard
from kv_quant.hf_cache import KVQuantCache, roundtrip
from transformers import LlamaConfig, LlamaForCausalLM
from transformers.cache_utils import DynamicCache


def tiny_model() -> LlamaForCausalLM:
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    return LlamaForCausalLM(config).eval()


def test_fp16_cache_matches_dynamic_cache() -> None:
    model = tiny_model()
    ids = torch.randint(0, 64, (1, 6))
    with torch.no_grad():
        ref = model(ids, past_key_values=DynamicCache(), use_cache=True).logits
        got = model(ids, past_key_values=KVQuantCache(QuantConfig()), use_cache=True).logits
    torch.testing.assert_close(got, ref, atol=1e-4, rtol=0)


def test_update_matches_quantizer_roundtrip() -> None:
    cache = KVQuantCache(QuantConfig(k_bits=4, v_bits=8, sink_tokens=0, group_size=64))
    k = torch.randn(1, 2, 3, 64, dtype=torch.float16)
    v = torch.randn(1, 2, 3, 64, dtype=torch.float16)
    out_k, out_v = cache.update(k, v, 0)
    torch.testing.assert_close(out_k, roundtrip(k, 4, "sym", 64), atol=1e-3, rtol=0)
    torch.testing.assert_close(out_v, roundtrip(v, 8, "asym", 64), atol=1e-3, rtol=0)


def test_sink_tokens_stay_fp16() -> None:
    cache = KVQuantCache(QuantConfig(k_bits=4, v_bits=4, sink_tokens=2, group_size=64))
    k = torch.randn(1, 2, 4, 64, dtype=torch.float16)
    out_k, _ = cache.update(k, k.clone(), 0)
    torch.testing.assert_close(out_k[:, :, :2], k[:, :, :2])
    assert not torch.equal(out_k[:, :, 2:], k[:, :, 2:])


def test_hadamard_roundtrip_is_identity() -> None:
    x = torch.randn(2, 3, 64)
    for scope, rotary in (("full", None), ("block_diag", 32)):
        rotated = fast_walsh_hadamard(x, scope=scope, rotary_dim=rotary, seed=7)
        torch.testing.assert_close(
            inverse_fast_walsh_hadamard(rotated, scope=scope, rotary_dim=rotary, seed=7),
            x,
            atol=1e-4,
            rtol=0,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_update_matches_cpu() -> None:
    config = QuantConfig(k_bits=4, v_bits=4, sink_tokens=0, group_size=64)
    k = torch.randn(1, 2, 3, 64, dtype=torch.float16)
    cpu_k, _ = KVQuantCache(config).update(k, k.clone(), 0)
    gpu_k, _ = KVQuantCache(config).update(k.cuda(), k.clone().cuda(), 0)
    torch.testing.assert_close(gpu_k.cpu(), cpu_k)
