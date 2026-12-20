# Adversarial review — `feat/kv-hf-cache`

Scope: `kv_quant/hf_cache.py`, `kv_quant/wrapper.py`, `tests/test_hf_cache.py`.

## Findings

1. **Hadamard cannot rotate Q and K together at the Cache layer.**
   `Cache.update(key_states, value_states, layer_idx)` receives no Q
   (transformers 5.13.0). Rotating K alone would change attention scores.
   - **Fixed** by rotating K into the seeded Walsh-Hadamard basis,
     quantizing/dequantizing there, then inverse-rotating K back before
     attention. Attention runs in the model's original basis; only the
     quantization error is shaped by the rotation.

2. **The old pre-RoPE projection hook double-rotated K.**
   `KVQuantWrapper._patch_attention` rotated Q/K before RoPE, which is not
   the quantization point and would compound with the cache rotation.
   - **Fixed** by removing the hook; `KVQuantCache` is the single owner of
     rotation, applied post-RoPE.

3. **Sink tokens must never be quantized.**
   - **Fixed** in `KVQuantCache.update`: positions `< sink_tokens` are left
     as the FP16 values written by `DynamicCache.update`; only the new
     positions beyond the sink are round-tripped.

4. **Paged storage / VRAM accounting is not reused here.**
   `HybridPagedKVCache.append` is `[seq, heads, dim]` and `materialize()`
   rebuilds the full sequence per call; HF calls `update()` per layer and
   expects incremental append. Integrating it is a cache-internals redesign.
   - **Won't do in this PR** — tracked as the follow-up paged-storage PR.
     This PR measures quality (real quantized forward), not VRAM savings.

5. **The fused Triton kernel is not on this path.**
   - **Won't do in this PR**; `tests/test_fused_kernel.py` remains the kernel
     parity gate. The CUDA test here only checks device parity of the codec.

6. **`past_kv` type changed from `HybridPagedKVCache` to `KVQuantCache`.**
   The wrapper stored it but never used it before; `tests/test_cache.py`
   only asserts `wrapper.cache is None` initially.
   - **Fixed** by updating the annotation and passing the cache as
     `past_key_values`; no test relied on the old type.
