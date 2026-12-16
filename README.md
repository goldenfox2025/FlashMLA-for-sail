# FlashMLA 2.1.0 for PPU

## Introduction

FlashMLA 2.1.0 is an efficient MLA kernel designed specifically for PPUs, powering the DeepSeek-V4 models.

This repository contains the following implementations:

**Sparse Attention Kernels**

*These kernels power DeepSeek Sparse Attention (DSA), as introduced in [this paper](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp)*

- Token-level sparse attention for the prefill stage, with BF16 KV cache
- Token-level sparse attention for the decoding stage,with BF16 / FP8 / FP4 KV cache
- Token-level sparse attention with native FP8

**Dense Attention Kernels**

- Dense attention for the decoding stage with BF16 KV cache

**Attention Warp Interleave Kernels**

- Added an optimized BF16 Warp Interleave kernel for dense decode, sparse decode and sparse prefill on 810E and M890. The kernel partitions all warps into two warp groups and interleaves their execution to overlap softmax computation with QK/PV GEMM operations. 

#### Test & benchmark MLA decoding (Sparse & Dense):

```bash
# Dense:
python tests/test_flash_mla_dense_decoding.py
# Sparse:
python tests/test_flash_mla_sparse_decoding.py
python tests/test_flash_mla_sparse_prefill.py
# Compare test:
python bench_flash_mla.py --baseline torch --target flash_mla --compare
```

## PPU Backend Extensions and Optimizations

The PPU version includes targeted optimizations around data movement, shared storage layout, matrix computation, warp specialization, metadata scheduling, and compilation backend orchestration.

- **AIU + TSM Swizzle data path**: Tiled Q/K/V and KV cache data are routed through the AIU for asynchronous movement, and a swizzle layout is applied when writing to TSM / shared memory, so that data in shared storage aligns more closely with the operand read pattern of the subsequent MMA operations, reducing extra reshuffling and memory access conflicts.
- **PPU Tensor Cell mapping**: The QK and PV multiply-accumulate operations are organized as tiled MMA and mapped onto PPU Tensor Cell instructions, together with accumulator layout conversion, covering the FP16/BF16 compute paths as well as the BF16 compute path used after reading an FP8 KV cache.
- **Warp interleave / CrossCut scheduling**: The dense MLA decoding path selects CrossCut and warp interleave schemes according to sequence length, batch size, and device capability, advancing QK, softmax, PV, and output write-back in an interleaved manner across warp groups to improve parallelism and pipeline utilization during the decoding stage.
- **Tile and register residency tuning**: Block shape, warp count, stage count, MMA atom shape, and Q register residency strategy are selected for different `seqlen_q`, head counts, page block sizes, top-k values, and KV cache formats, matching the differing memory-access/compute ratios of dense decoding, sparse prefill, and sparse decoding.
- **Metadata + Split-KV load balancing**: Metadata precomputes the intra-batch tile partitioning and split count before execution, and the decoding kernel dispatches work according to this metadata, improving load balancing for long/short sequences, variable-length batches, top-k sparse attention, and multi-split scenarios.
- **Sparse / FP8 KV cache path optimizations**: The DSA decoding path supports token-level sparse attention, extra KV, attention sink, and top-k length scenarios; an FP8 KV cache is dequantized after being read and then computed in BF16, reducing KV cache bandwidth pressure.
- **Compilation options assisting backend orchestration**: The build parameters enable PPU/AIU support and configure backend optimization options such as register count, matrix address sinking, asynchronous address sinking, load/store address sinking, warpage, and virtual register reordering, helping the compiler better orchestrate memory access, register usage, and the compute pipeline.

## Requirements

- PPU SDK
- ZW 610 / 610E / 810 / 810E / M890
- PyTorch 2.0 or later (a Docker image matching the PPU SDK version is recommended).

## Installation

```bash
python -m pip install setuptools setuptools-scm
python setup.py install
```

## Sparse quantized attention on PPU0015

`flash_mla_with_kvcache` selects native computation for a `float8_e4m3fn`
cache with shape `[pages, page_size, 1, D]`. D is 512 or 576, value dimension
is 512, and query heads are a positive multiple of eight. Q can be E4M3 or
BF16; BF16 Q is converted inside attention. Sparse lists must encode their
own causal/window masks. The packed byte-cache interfaces remain distinct.

The direct `flash_mla_sparse_quantized_fwd` and
`flash_mla_sparse_quantized_decode_fwd` APIs accept flat cache rows and a
`QuantizedAttentionConfig`. Tensor dtypes describe physical storage; the config
separately describes `q_storage` / `kv_storage`, `qk_compute`, `probability`, and
`q_scale` / `kv_scale`. Scalar dequantization scales are supplied directly, e.g.
`QuantizedAttentionConfig(q_scale=0.25, kv_scale=2.0)`. The same fields can hold
tensor scales, with logical `q_scale_block_shape` / `kv_scale_block_shape` fields
reserved for future backends. The current implementation supports E4M3 compute
and scalar per-tensor scales only; tensor scales, nonempty block shapes and other
formats are rejected before launch. FP4 is not implemented.
The combined QK scale and KV output scale must be finite, positive FP32 normal
values; values that would overflow or flush to zero are rejected before launch.

The paged native API uses unit operand scales. It supports attention sinks, per-query lengths,
preallocated BF16 output, and an additional E4M3 cache. Direct APIs return
base-2 LSE and `-inf` for empty rows; the paged API returns natural LSE and
`+inf` for empty rows. Empty attention outputs are zero.

Decode scheduling is internal: callers do not pass `num_cta`. Split counts
follow the device's CU count and query/head work, with full-head tiled kernels
for sufficiently large grids. The variable-query D512/D576 verify specialization
validates shared indices on-device before reusing KV; incompatible requests retain independent
masks. Its measured crossover thresholds are isolated in
`csrc/api/sparse_quantized.h`. They are performance tuning values for M890P,
not general model constraints. Retired experiment-only overrides are excluded
from production dispatch.

Native Q8/KV8/P8 is an approximate output contract. Tests prioritize final
output relative L2, finite values, and empty/masked rows. LSE proximity does
not justify an output-equivalent slowdown. Standard test inputs satisfy an
aggregate output relative L2 below 4%; adversarial cancellation/shift inputs
can exceed this bound. This is an operator-level contract, not a claim about
full-model quality or speculative acceptance rate.

### V3.2 fused FP8 prefill

On PPU0015 (SM89), call
`flash_mla.fused_norm_rope_attn_rope_cast.prefill(..., use_fp8_compute=True)`
for E4M3 QK and PV with FP32 accumulation. Use D576 with 8, 64 or 128
query heads. Set `n_wv_group=heads // 8` and `num_per_channels=4096`.
Pass `False` for `enable_q_norm`, `use_tma_aligned_col_major_sf`,
`round_sf` and `use_packed_ue8m0`.

* Q has shape `[tokens, heads, 576]`. Permuted BF16 projection output
  uses the existing fused RoPE step and defaults to BF16 compute.
  Post-RoPE E4M3 Q in natural head order selects FP8 automatically.
* KV contains flat `[rows, 1, 576]` BF16 or E4M3 rows. Use 16-byte-aligned
  Q and KV rows. Both inputs accept E4M3 bytes in `torch.uint8`.
  The scalar dequantization scales `q_scale` and `kv_scale` default to 1.
  BF16 operands are divided by their scale before conversion. Supply
  E4M3 operands already quantized. BF16 KV is converted once per call.
  The combined QK scale must keep the largest possible absolute D576
  E4M3 score below the softmax limit of 1e30 in base-2 units.
* Indices are int32 `[tokens, 1, topk]` with 0 to 2176 slots. Out-of-range
  indices and positions beyond each optional `topk_length` are masked.
* The four results are FP8 output in WV layout `[tokens, heads // 8, 4096]`,
  FP32 scales `[tokens, heads // 8, 1]`, maximum logit and natural-log LSE.
  The last two have shape `[tokens, heads]` and use
  quantized QK scores before sink scaling. An empty row returns zero
  output, maximum `-inf` and LSE `+inf`.

On 39-CU M890P devices, eligible H8 prefill calls share the two- and
three-stage BM16 native FP8 kernels with unfused attention. Fused
prefill retains the true maximum and writes WV output directly.
Small H8 batches with long, fixed-length lists can use the same compact
Split-KV kernel as decode. Prefill also merges the per-partition maxima.

H64 and H128 prefill use the resident-Q N128 scan for sufficiently
large grids with contiguous KV and indices and complete N128 tiles.
They share one fused instance across Q formats and load methods. H128
uses two groups of 64 heads. Other shapes use compact flat gathers.
On 39-CU devices, H64 and H128 prefill can reuse the decode Split-KV
and combine kernels for up to 16 queries with fixed lengths and TopK
of at least 512 in multiples of 64. The BM64 compact
kernel also handles eligible flat, non-fused decode calls.

### V3.2 fused FP8 decode

`flash_mla.fused_norm_rope_attn_rope_cast.decode(..., use_fp8_compute=True)`
selects fused E4M3 QK/PV on PPU0015/M890P. With the flag omitted, only
D576 queries stored as 3D `torch.float8_e4m3fn` or `torch.uint8` tensors
select native FP8. BF16 queries default to BF16 compute. Explicit `False`
requires BF16 Q. Decode returns FP8 output, FP32 scales and natural-log LSE.

The V3.2 D576 path supports 8 or 64 heads, permuted BF16 Q with
16-byte-aligned rows, and one paged KV cache stored as E4M3 or uint8.
The last dimension selects the layout. Legacy rows have 656 bytes and
native FP8 compute also accepts contiguous 576-byte E4M3 rows. KV pages must be
nonoverlapping with 16-byte-aligned bases and strides. Set
`num_per_channels=4096` for row-major FP32 scales per token and WV group.
Use the same WV groups and format flags as prefill, with Q norm disabled.
Pass int32 `indices_in_kvcache` of shape `[tokens, topk]`. V3.2 supports
per-query lengths and attention sinks. The index width rounds up to a
multiple of 64 and is capped at 2176 padded entries.

For FP8 Q, pass `E4M3(rotated_q / q_scale)` in the same head-major
`[s_q, h_q, 576]` layout as `flash_mla_sparse_quantized_decode_fwd`.
Raw `torch.uint8` bytes are also accepted. Each token must be contiguous,
with a 16-byte-aligned base and a nonoverlapping, 16-byte-aligned stride.
Pass `token_positions` and `cos_sin_cache` as usual. Only BF16 Q uses them
to apply RoPE on chip before division by `q_scale` and E4M3 conversion.

For 656-byte rows, decode applies the cache's stored block scales before
dividing by `kv_scale` and casting the staged KV to E4M3. Compact 576-byte
rows already contain these E4M3 values. QK restores both scalar scales once.
PV uses the first 512 KV channels and restores `kv_scale` in the output.
Both QK and PV use FP32 accumulators. Small grids can partition a
query's keys across CTAs. In that case a second kernel combines FP32 partial
outputs and log-sum-exp values, applies the sink once, and quantizes the
result. Each replay reads the current indices and per-query lengths.

#### Writing a compact cache

Allocate the cache once. Pass new rows and their physical slots on each
step. In this example, `decode_args` holds the usual Q, indices, scales and
format arguments except for `k_cache`, `kv_scale` and `use_fp8_compute`.

```python
from flash_mla import fused_norm_rope_attn_rope_cast as fused

k_cache = torch.empty((num_pages, page_size, 1, 576),
                      device=decode_args["q"].device, dtype=torch.uint8)

# Write all referenced slots before the first read and after page reuse.
fused.update_v32_fp8_cache_(k_cache, slot_mapping, new_rows, kv_scale=kv_scale)
out, out_sf, lse = fused.decode(**decode_args, k_cache=k_cache,
                                kv_scale=kv_scale, use_fp8_compute=True)
```

Use a contiguous int64 vector of unique, in-range slots on the cache
device (`page * page_size + offset`). The input is a separate contiguous
`[N, 576]` tensor quantized at `kv_scale`, or `[N, 656]` legacy rows.
Keep `kv_scale` fixed for the lifetime of the cache. Order updates before
decode on each replay. The caller owns page allocation and slot validity.

For best latency, supply prequantized rows. They need only a scatter.
The 656-byte update uses PyTorch operations to convert the changed rows
before scattering. This overhead can dominate small batches. Callers that
already maintain a 656-byte cache can pass it directly to decode. No
second cache is required. At 32,768 slots a compact cache takes 18 MiB
and a legacy cache takes 20.5 MiB, excluding page padding.

Compact decode shares fused prefill's kernel instances and skips the
maximum-logit output. Eligible fused and non-fused V3.2 calls share a
kernel template for QK, online softmax and PV.
`flash_mla_sparse_quantized_decode_fwd` reads flat 576-byte E4M3 KV
rows with E4M3 or BF16 Q. The non-fused API returns BF16 output and a
base-2 LSE that is `-inf` on empty rows. Fused decode returns natural-log LSE
and `+inf` on empty rows. The non-fused API selects its kernel automatically.

Quantizing Q, KV and attention probabilities can change the result.
Output scales follow the existing projection layout and are independent of
the input scales. Run the fused and unfused operator tests with

```bash
python -m pytest -q tests/test_sparse_quantized.py
```

<details>
<summary>V3.2 decode kernel selection on M890P</summary>

In the N64 path, the first KV fetch overlaps Q packing and four
lanes gather each KV row for H8 and H64. Each lane converts one 128-channel
NoPE block with its own scale. If the conversion multiplier is one,
the lane keeps the E4M3 block in place. The warp can use exact packed
FP16 multiplication if every valid block's scale times the reciprocal of
`kv_scale` is a power of two in `[2^-14, 128]`. Otherwise it uses FP32
to avoid serializing two conversion paths. Both arithmetic paths
requantize to E4M3 once.
Complete queries pack the output directly from PV registers.

For 656-byte rows, H8 and H64 fused decode read the paged cache directly
in the compact attention kernel. Each CTA converts the rows selected by its
query as it loads a tile. This avoids a separate bitmap, a full-size
converted KV pool and extra kernel launches. Queries that share a row
each perform the conversion. Split-KV still uses temporary storage for
partial outputs and the reduction.

On SM89 with 39 compute units, 656-byte fused decode and flat-cache
non-fused decode share a tail schedule for single-pool D576 H64 E4M3 Q
with contiguous Q and indices, no length tensor, 65536 through 262144 KV
rows and TopK from 512 through 2048 in steps of 64. A batch with 78 or 156
prefix queries plus a non-zero tail launches the prefix unsplit and runs
the tail through the existing
small-batch split and merge kernels, which write directly to the output
and LSE slices. Only the tail allocates split workspace. Fused decode
splits a tail of up to 8 queries for TopK below 1024 and up to 19 queries
for TopK of 1024 or more. Non-fused decode splits up to 19 trailing
queries for both prefixes at TopK of 1536 or more, except a 156-query
prefix with 9 through 19 trailing queries on pools below 131072 rows needs
TopK of 1600 or more. With a 78-query prefix, it also splits up to 8
trailing queries for TopK from 1024 through 1472.
The earlier two-way split for 79 through 97 queries at TopK 1792, 1920 and
2048 splits direct-read KV into two equal parts, uses about 19.8 to 24.3
MiB of temporary workspace, and applies when the prefix and tail schedule
is unavailable.

The non-fused API reuses the N128 resident-Q kernel on SM89 with 39 compute
units for single-pool H64 decode dispatches that use one split, with
contiguous, aligned Q/KV/output, when there are more than 39 queries and
the KV pool fits the gather cache budget.
BF16 Q uses this kernel for TopK 256 through 2048 in steps of 64. E4M3 Q
uses it for TopK 256, 320, 384 and 448, and for widths ending in a 64-key
tail through TopK 1984. Each partial tile reads only the actual index row
and masks the 64 missing keys. The non-fused N128 path also supports
a large-pool case. For contiguous, aligned
D576 H64 non-fused E4M3 decode dispatches with 39 compute units, one KV
pool, one split, one query per request, LSE output and no maxima, a KV pool
beyond four times the L2 cache size is eligible when there is no
`topk_length` tensor, TopK is from 256 through 2048 in steps of 64, and the
pool has 131073 through 262144 physical rows.
Outside the shared tail schedule above, other E4M3 Q cases keep their
existing schedule. Other eligible BF16 Q calls with TopK of at least 512
share the fused N64 main loop starting at 78 queries. At TopK 128, both Q
types use the shared loop starting at 624 queries (16 waves). Smaller H64
batches continue to use their existing kernels.

In the shared V3.2 H64 loop, one thread per head computes the normalization
factor, including the optional attention sink. The existing final CTA
barrier publishes these factors to all PV warps. For eligible power-of-two
scales, fused decode reads each 128-channel NoPE block in eight 16-byte
chunks before writing it back, including for short TopK lists. Compact
576-byte rows skip this conversion. Smaller head tiles use per-lane
normalization.

</details>

### Variable draft lengths

MTP and DSpark attention support 2-8 draft tokens. When verification includes
one additional target token, pass 3-9 query rows per request. Keep per-query
causal/window masks in `indices`; shared-index folding requires identical lists.
Grouped native Q uses `[B,S,H,D]`; the query axis preserves request boundaries
for KV reuse. Each row of flattened `[B*S,1,H,D]` Q is scheduled independently.
No separate query-count argument is required.
Verify reuse and its independent fallback use the actual request query count;
shape/device heuristics still decide whether reuse is worthwhile.

## Usage

### MLA Decoding

To use the MLA decoding kernels, call get_mla_metadata once before the decoding loop to get the tile scheduler metadata. Then, call flash_mla_with_kvcache in each decoding step. For example:

```python
from flash_mla import get_mla_metadata, flash_mla_with_kvcache

tile_scheduler_metadata, num_splits = get_mla_metadata(
    cache_seqlens,
    s_q * h_q // h_kv,
    h_kv,
    h_q,
    is_fp8,
    topk,
)

for i in range(num_layers):
    ...
    o_i, lse_i = flash_mla_with_kvcache(
        q_i, kvcache_i, block_table, cache_seqlens, dv,
        tile_scheduler_metadata, num_splits,
        is_causal, is_fp8_kvcache, indices,
    )
    ...
```

Where

- `s_q` is the number of q tokens per q sequence. If MTP (speculative decoding) is disabled, it should be 1.
- `h_kv` is the number of key-value heads.
- `h_q` is the number of query heads.

See `tests/test_flash_mla_dense_decoding.py` for a complete example.

**FP8 KV Cache:**
If `is_fp8_kvcache` is set to `True`, the kernel reads the KV cache in the "FP8 with scale" format (described below). It dequantizes the cache to bfloat16 and performs attention computation in bfloat16. The output is also in bfloat16.


**Sparse Attention (`indices` tensor):**
The `indices` tensor (if provided) enables token-level sparse attention by instructing the kernel to compute attention only for specified tokens.

-   **Shape:** `indices` should be a 3D tensor of shape `(batch_size, seq_len_q, topk)`.
-   **Format:** `indices_in_kvcache[i][j][k] = (the index of the page block where token t resides) * page_block_size + (the offset of token t within the page block)`, where `t` is the k-th token for the j-th query sequence in the i-th batch. Since the index of the page block has already been encoded into `indices_in_kvcache`, the kernel does not require the `block_table` parameter.
-   **Invalid entries:** Set invalid indices to `-1`.

**Return Values:**
The kernel returns `(out, lse)`, where:
-   `out` is the attention result.
-   `lse` is the log-sum-exp value of the attention scores for each query head.

See `tests/test_flash_mla_sparse_decoding.py` for a complete example.

### Sparse MLA Prefill

For the sparse MLA prefill kernel, call `flash_mla_sparse_fwd` directly with the following parameters:
-   `q`: Query tensor of shape `[s_q, h_q, d_qk]`
-   `kv`: Key-Value tensor of shape `[s_kv, h_kv, d_qk]`
-   `indices`: Indices tensor of shape `[s_q, h_kv, topk]`
-   `sm_scale`: A scalar value

**Note on batching:** This kernel does not support a batch dimension. For multi-batch inference, reshape the input tensors and adjust the `indices` parameter to simulate batch processing.

**Invalid indices:** Set invalid entries in `indices` to `-1` or any number `>= s_kv`.

**Return Values and Equivalent PyTorch Code:**
The kernel returns `(out, max_logits, lse)`. This is equivalent to the following PyTorch operations:

```python
Q: [s_q, h_q, d_qk], bfloat16
kv: [s_kv, h_kv, d_qk], bfloat16
indices: [s_q, h_kv, topk], int32

kv = kv.squeeze(1)  # [s_kv, d_qk], h_kv must be 1
indices = indices.squeeze(1)    # [s_q, topk]
focused_kv = kv[indices]    # For the i-th sequence (s_q), the corresponding KV tokens are selected from the KV cache based on indices[i, :]. This operation results in a tensor of shape [s_q, topk, d_qk].

P = (Q @ focused_kv.transpose(-1, -2)) * sm_scale * math.log2(math.e)    # [s_q, h_q, topk]
max_logits = P.max(dim=-1) # [s_q, h_q]
lse = log2sumexp2(P, dim=-1, base=2)   # [s_q, h_q], "log2sumexp2" means that the exponentiation and logarithm are base-2
S = exp2(P - lse)      # [s_q, h_q, topk]
out = S @ focused_kv  # [s_q, h_q, d_qk]

return (out, max_logits, lse)
```

See `tests/test_flash_mla_sparse_prefill.py` for a complete example.

## When you encounter issues
If you encounter bugs, please open a GitHub Issue!

## Acknowledgement

FlashMLA is inspired by [FlashAttention 2&3](https://github.com/dao-AILab/flash-attention/) and [cutlass](https://github.com/nvidia/cutlass) projects.
