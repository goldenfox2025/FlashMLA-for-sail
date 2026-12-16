/******************************************************************************
 * Copyright (c) 2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
 ******************************************************************************/
#pragma once

// One CTA per query, two warpgroups of 32 heads. A and B are consecutive
// blocks of 64 keys. They share one online softmax and one PV accumulator
// per head, so no split-K reduction or workspace is required.
// Included after v32_head_split.cuh in the shared H64 translation unit.
namespace flashmla::dsa::hs64::v32_split::whole {
#if ACOMPUTE_VERSION >= 10500
struct Output {
    static constexpr int kBlockM = 64, kHeadDim = 512, kArch = 89;
    static constexpr bool kPerTokenScale = true, kHeadSplitBf16Output = false;
    static constexpr bool kHeadSplitWarpBlock32 = false, kHeadSplitFusedNorm = false;
};

// The first pair lands in distinct KV banks. While processing A and B,
// expand A' in the free bank and park the top half of B' in the retired
// QK exchange. B' can overwrite A only once all warps have consumed it.
struct Panel {
    uint4* raw;
    uint4* banks;
    uint4* rope_banks;
    uint4* dst;
    int off;
    uint4 reg[3]; // Two low FP8 chunks and the RoPE fragment.

    __device__ __forceinline__ void prefetch_second(const View& p, const int* ids, int block, int tid, uint4* scratch) {
        const int idx = ids[block * 64 + tid / 8];
        const bool ok = idx != -1;
        const uint8_t* ptr = static_cast<const uint8_t*>(p.k_ptr) + size_t(ok ? uint32_t(idx) : 0u) * 16;
        const int r = (tid & 255) >> 3, lane = tid & 7;
        dst = banks + (block % 3) * 4096 + (tid >> 8) * 2048;
        off = (r / 16) * 256 + (lane / 4) * 128 + (r % 16) * 8 + (((lane & 3) * 2) ^ (r & 7));
        auto stage = [&](uint4* to, int offset) {
            __ppu_pipeline_memcpy_async_zfill(to, ptr + offset, 16, ok ? 0 : 16, 1);
        };
        stage(scratch + tid, 256 + 16 * lane);
        stage(scratch + tid + 512, 384 + 16 * lane);
        if (!lane)
            stage(raw + tid / 8, 512);
        FLASH_MLA_PIPE_COMMIT();
        reg[0] = ok ? __ldg(reinterpret_cast<const uint4*>(ptr) + lane) : uint4{};
        reg[1] = ok ? __ldg(reinterpret_cast<const uint4*>(ptr + 128) + lane) : uint4{};
        reg[2] = ok ? __ldg(reinterpret_cast<const uint4*>(ptr + 528) + lane) : uint4{};
    }

    __device__ __forceinline__ void publish_second(int tid, uint4* scratch) {
        const int r = (tid & 255) >> 3, lane = tid & 7;
        rope_banks[512 + (tid >> 8) * 256 + r * 8 + (lane ^ (r & 7))] = reg[2];
        FLASH_MLA_PIPE_WAIT_PRIOR(0);
        __syncwarp();
        const auto sc = reinterpret_cast<float4*>(raw)[tid / 8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const auto a = j < 2 ? reg[j] : scratch[tid + 512 * (j - 2)];
            const float scale = reinterpret_cast<const float*>(&sc)[j];
            dst[j * 512 + off] = flash::fp8_e4m3x8_to_scaled_bf16x8_bits(uint2{a.x, a.y}, scale);
            dst[j * 512 + (off ^ 1)] = flash::fp8_e4m3x8_to_scaled_bf16x8_bits(uint2{a.z, a.w}, scale);
        }
    }

    __device__ __forceinline__ void prefetch(const View& p, const int* ids, int block, int tid) {
        const int idx = ids[block * 64 + tid / 8];
        const bool ok = idx != -1;
        const uint8_t* ptr = static_cast<const uint8_t*>(p.k_ptr) + size_t(ok ? uint32_t(idx) : 0u) * 16;
        const int r = (tid & 255) >> 3, lane = tid & 7;
        dst = banks + (block % 3) * 4096 + (tid >> 8) * 2048;
        off = (r / 16) * 256 + (lane / 4) * 128 + (r % 16) * 8 + (((lane & 3) * 2) ^ (r & 7));
        auto stage = [&](uint4* d, int k) {
            __ppu_pipeline_memcpy_async_zfill(d, ptr + k, 16, ok ? 0 : 16, 1);
        };
#pragma unroll
        for (int j = 0; j < 4; ++j)
            stage(dst + 512 * j + off, j * 128 + 16 * lane);
        if (block < 2)
            stage(rope_banks + block * 512 + (tid >> 8) * 256 + r * 8 + (lane ^ (r & 7)), 528 + lane * 16);
        else
            reg[2] = ok ? __ldg(reinterpret_cast<const uint4*>(ptr + 528) + lane) : uint4{};
        if (!lane)
            stage(raw + tid / 8, 512);
        FLASH_MLA_PIPE_COMMIT();
    }

    // Keep the index by reference. On PPU15 this improves scheduling in
    // the paired pipeline. The second copy may still be in flight.
    __device__ __forceinline__ void publish(const int& tid, bool pending_copy = false) {
        if (pending_copy)
            FLASH_MLA_PIPE_WAIT_PRIOR(1);
        else
            FLASH_MLA_PIPE_WAIT_PRIOR(0);
        __syncwarp();
        const auto scales = reinterpret_cast<float4*>(raw)[tid / 8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const auto a = dst[j * 512 + off];
            const float s = reinterpret_cast<const float*>(&scales)[j];
            dst[j * 512 + off] = flash::fp8_e4m3x8_to_scaled_bf16x8_bits(uint2{a.x, a.y}, s);
            dst[j * 512 + (off ^ 1)] = flash::fp8_e4m3x8_to_scaled_bf16x8_bits(uint2{a.z, a.w}, s);
        }
    }
};

struct Storage {
    Element banks[3 * 64 * 512];
    float4 exchange[2 * 512];
    Element rope[2 * 64 * 64];
    uint4 prob[2][512];
    int last_tile[16]; // One entry per warp, used only to trim trailing padding.
    unsigned masks[64];
    int offsets[flash::kV32MaxIndices];
    alignas(16) unsigned char votes[16];
    float factors[64];
    float reduction[2 * 64];
    uint4 raw[128]; // One float4 of per-channel-group scales for each KV row.
};

__device__ __forceinline__ void split_exchange_write(const float (&scores)[2][8], float (&vals)[8], float4* exchange,
                                                     int tid, int side) {
#pragma unroll
    for (int n = 0; n < 2; ++n) {
        vals[n * 4 + 0] = side ? scores[n][2] : scores[n][0];
        vals[n * 4 + 1] = side ? scores[n][3] : scores[n][1];
        vals[n * 4 + 2] = side ? scores[n][6] : scores[n][4];
        vals[n * 4 + 3] = side ? scores[n][7] : scores[n][5];
        exchange[tid + n * 512] = make_float4(side ? scores[n][0] : scores[n][2], side ? scores[n][1] : scores[n][3],
                                              side ? scores[n][4] : scores[n][6], side ? scores[n][5] : scores[n][7]);
    }
}

__device__ __forceinline__ void merge_exchange(float (&vals)[8], const float4* exchange, int tid) {
#pragma unroll
    for (int n = 0; n < 2; ++n) {
        const float4 a = exchange[(tid ^ 128) + n * 512];
        vals[n * 4 + 0] += a.x;
        vals[n * 4 + 1] += a.y;
        vals[n * 4 + 2] += a.z;
        vals[n * 4 + 3] += a.w;
    }
}

template <int kKeyLookahead>
__device__ __forceinline__ void qk_panel(uint32_t base, uint32_t rope_base, const uint4 (&qs)[18],
                                         float (&scores)[2][8], int n_pair, int side) {
    const uint32_t kb = base + uint32_t(n_pair) * 2048u;
    const uint32_t rb = rope_base + uint32_t(n_pair) * 256u;
    auto load_key = [&](int step) {
        const int j = step >> 1;
        const int n = step & 1;
        if (j < 16) {
            const int cube = side * 4 + (j >> 2);
            const int r = (j & 3) << 1;
            return read_paired_matrix<false>(kb + 256u * uint32_t(cube & ~1) + 256u * uint32_t(n) +
                                                 uint32_t(r + (cube & 1)),
                                             64, 129 - 2 * (cube & 1));
        }
        const int r = side * 4 + ((j & 1) << 1);
        return read_paired_matrix<false>(rb + 128u * uint32_t(n) + uint32_t(r), 64, 1);
    };

    uint4 keys[kKeyLookahead];
    cute::for_each(cute::make_seq<kKeyLookahead>{}, [&](auto i) {
        constexpr int step = decltype(i)::value;
        keys[step] = load_key(step);
    });
    float s0[8] = {};
    float s1[8] = {};
    cute::for_each(cute::make_seq<36>{}, [&](auto i) {
        constexpr int step = decltype(i)::value;
        if constexpr ((step & 1) == 0)
            bf16_mma(s0, qs[step >> 1], keys[step % kKeyLookahead]);
        else
            bf16_mma(s1, qs[step >> 1], keys[step % kKeyLookahead]);
        if constexpr (step >= 1 && step + kKeyLookahead - 1 < 36)
            keys[(step - 1) % kKeyLookahead] = load_key(step + kKeyLookahead - 1);
    });
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        scores[0][i] = s0[i];
        scores[1][i] = s1[i];
    }
}

template <int kDepth>
__device__ __forceinline__ void pv_panel(uint32_t base, const void* prob_panel, float (&out)[2][4][8], int wg,
                                         int pv_warp) {
    const uint32_t pb = matrix_base(prob_panel) + uint32_t(wg) * 256u;
    const uint32_t vb = base + uint32_t(pv_warp >> 1) * 512u + uint32_t(pv_warp & 1);
    auto value = [&](int t) {
        return read_paired_matrix<true>(
            vb + 2048u * uint32_t(t / 8) + 256u * uint32_t((t / 4) & 1) + 2u * uint32_t(t & 3), 128, 64);
    };

    uint4 values[kDepth];
    cute::for_each(cute::make_seq<kDepth>{}, [&](auto i) {
        constexpr int t = decltype(i)::value;
        values[t] = value(t);
    });
    cute::for_each(cute::make_seq<4>{}, [&](auto kc) {
        constexpr int k = decltype(kc)::value;
        const uint4 pa = read_matrix(pb + 2u * uint32_t(k));
        const uint4 pc = read_matrix(pb + 128u + 2u * uint32_t(k));
        cute::for_each(cute::make_seq<4>{}, [&](auto jc) {
            constexpr int j = decltype(jc)::value;
            constexpr int t = 4 * k + j;
            bf16_mma(out[0][j], pa, values[t % kDepth]);
            bf16_mma(out[1][j], pc, values[t % kDepth]);
            if constexpr (t + kDepth < 16)
                values[t % kDepth] = value(t + kDepth);
        });
    });
}

__device__ __forceinline__ void run(const View& p, char* storage) {
    static_assert(sizeof(Storage) <= 256 * 1024);
    auto& plan = *reinterpret_cast<Storage*>(storage);
    const int tid = threadIdx.x, wg = tid >> 8, lane = tid & 31;
    const int m = (tid >> 5) & 1, n_pair = (tid >> 6) & 1, side = (tid >> 7) & 1;
    const int first_head = wg * 32 + m * 16;
    const int head = first_head + lane / 4 + side * 8;
    const int batch = blockIdx.z, query = blockIdx.x;
    const int* index = p.indices_ptr + int64_t(batch) * p.indices_batch_stride + int64_t(query) * p.indices_row_stride;
    // Round up to a pair. The companion of an odd last tile is fully masked.
    const int ntiles = (1 + flash::v32_live_tiles<512, 64>(index, p.topk, plan.last_tile, tid)) & ~1;
    const auto* q_base =
        static_cast<const Element*>(p.q_ptr) + int64_t(batch) * p.q_batch_stride + int64_t(query * 64) * p.q_row_stride;
    const bool fused = p.out_fp8 != nullptr;
    auto panel_base = [&](int i) { return matrix_base(plan.banks + (i % 3) * 64 * 512); };
    auto rope_base = [&](int i) { return matrix_base(plan.rope + (i & 1) * 64 * 64); };
    Panel next_panel, other;
    next_panel.raw = plan.raw;
    other.raw = plan.raw + 64;
    next_panel.banks = other.banks = reinterpret_cast<uint4*>(plan.banks);
    next_panel.rope_banks = other.rope_banks = reinterpret_cast<uint4*>(plan.rope);
    // Reuse B's score exchange for the high FP8 chunks of the next B.
    auto* scratch = reinterpret_cast<uint4*>(plan.exchange);
    float out[2][4][8]{};
    float maximum = -INFINITY, sum = 0.f;
    const int pv_warp = (tid >> 5) & 7;

    // Read four indices per thread first, then issue Q before consuming
    // them. This overlaps the Q copy with page offsets and mask generation.
    static_assert(flash::kV32MaxIndices == 4 * 512);
    int indices[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        indices[i] = __ldg(index + tid + 512 * i);

    // Q uses bank 2 and the first 8 KiB of the exchange until its
    // 18 fragments have been loaded. The initial pair uses banks 0 and 1.
    static_assert(offsetof(Storage, exchange) == 3 * 64 * 512 * sizeof(Element));
    auto* qtmp = reinterpret_cast<Element*>(storage) + 2 * 64 * 512;
    if (fused)
        load_fused_q(p, batch, qtmp, tid);
    else
        stage_v32_bf16_q_async(q_base, p.q_row_stride, qtmp, tid);

    // Offsets are in 16-byte units (656 / 16 = 41). Fused inserts a 656-byte pad after
    // each page of 64 rows. Both paths use the same bounds and masks.
#pragma unroll
    for (int i = 0; i < flash::kV32MaxIndices; i += 512) {
        const int id = indices[i / 512];
        const uint32_t word = __ballot_sync(0xffffffffu, uint32_t(id) < uint32_t(p.num_blocks) * p.page_block_size);
        if (!lane)
            plan.masks[(i + tid) / 32] = word;
        uint32_t row = uint32_t(id);
        if (fused)
            row += row >> 6;
        plan.offsets[i + tid] = (uint32_t(id) < uint32_t(p.num_blocks) * p.page_block_size) ? int(row * 41u) : -1;
    }
    if (!fused)
        FLASH_MLA_PIPE_WAIT_PRIOR(0);
    __ppu_barrier_sync(0, 512, 15u);
    next_panel.prefetch(p, plan.offsets, 0, tid);
    other.prefetch(p, plan.offsets, 1, tid);
    uint4 qs[18];
    load_v32_bf16_q_fragments(qtmp, qs, tid);
    next_panel.publish(tid, true);
    other.publish(tid);
    __ppu_barrier_sync(0, 512, 15u);
    // Stage five key and four value fragments ahead of the MMA stream.
    constexpr int kKeyLookahead = 5, kValueLead = 4;
#pragma unroll 1
    for (int first = 0; first < ntiles; first += 2) {
        const int bank_a = first, bank_b = first + 1;

        const bool has_next_a = first + 2 < ntiles;
        if (has_next_a)
            next_panel.prefetch(p, plan.offsets, first + 2, tid);

        // Lay out A by 16-head slice so the 128-thread row barrier
        // protects its exchange as it turns into probability storage.
        const int e = (2 * wg + m) * 128 + (2 * side + n_pair) * 32 + lane;
        float scores[2][8];
        float vals_a[8];
        qk_panel<kKeyLookahead>(panel_base(bank_a), rope_base(bank_a), qs, scores, n_pair, side);
        split_exchange_write(scores, vals_a, reinterpret_cast<float4*>(plan.prob), e, side);

        float vals_b[8] = {};
        qk_panel<kKeyLookahead>(panel_base(bank_b), rope_base(bank_b), qs, scores, n_pair, side);
        split_exchange_write(scores, vals_b, plan.exchange, tid, side);
        hs64_scoped_barrier_sync<Hs64BarrierScope::Shared>(4 + 4 * wg + 2 * n_pair + m, 64);
        // A's side bit is 64 in the reordered exchange, B's is 128.
        // merge_exchange flips bit 128 internally.
        merge_exchange(vals_a, reinterpret_cast<const float4*>(plan.prob), e ^ (64 ^ 128));
        merge_exchange(vals_b, plan.exchange, tid);

        const uint32_t ma = hs64_warp_uniform(plan.masks[2 * first + n_pair]);
        const uint32_t mb = hs64_warp_uniform(plan.masks[2 * first + 2 + n_pair]);
        if (__builtin_expect((ma & mb) != 0xffffffffu, false)) {
#pragma unroll
            for (int i = 0; i < 8; i++) {
                const auto bit = 1u << (2 * (lane & 3) + 8 * (i >> 1) + (i & 1));
                if (!(ma & bit))
                    vals_a[i] = -INFINITY;
                if (!(mb & bit))
                    vals_b[i] = -INFINITY;
            }
        }
        auto pack = [&](float center) {
            float partial[4] = {};
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const int k = 32 * n_pair + 2 * (lane & 3) + j * 8;
                const int col = k ^ ((head & 7) * 8);
                const float a0 = exp2f(vals_a[2 * j] * p.scale_softmax_log2 - center);
                const float a1 = exp2f(vals_a[2 * j + 1] * p.scale_softmax_log2 - center);
                const float b0 = exp2f(vals_b[2 * j] * p.scale_softmax_log2 - center);
                const float b1 = exp2f(vals_b[2 * j + 1] * p.scale_softmax_log2 - center);
                partial[j] = (a0 + a1) + (b0 + b1);
                reinterpret_cast<unsigned*>(plan.prob[0])[head * 32 + col / 2] = pack_pair(a0, a1);
                reinterpret_cast<unsigned*>(plan.prob[1])[head * 32 + col / 2] = pack_pair(b0, b1);
            }
            return (partial[0] + partial[1]) + (partial[2] + partial[3]);
        };
        // Retire the QK exchange before overwriting with probabilities.
        hs64_scoped_barrier_sync<Hs64BarrierScope::Shared>(12 + 2 * wg + m, 128);
        if (has_next_a)
            other.prefetch_second(p, plan.offsets, first + 3, tid, scratch);
        // Allow six bits of headroom above the running maximum. If any
        // lane might exceed the current center, recompute the exact
        // maximum for its warpgroup and rescale the accumulated PV.
        float current = 0.f;
        bool redo = first == 0;
        if (first != 0) {
            current = pack(maximum == -INFINITY ? 0.f : maximum);
            const bool exceed = __any_sync(0xffffffffu, maximum == -INFINITY || !(current <= 1.f));
            if (!lane)
                plan.votes[tid >> 5] = exceed;
            hs64_scoped_barrier_sync<Hs64BarrierScope::Shared>(2 + wg, 256);
            uint2 vote;
            cutlass::arch::shared_load<8>(&vote, cute::cast_smem_ptr_to_uint(plan.votes + wg * 8));
            redo = hs64_warp_uniform(vote.x | vote.y) != 0;
        }
        if (__builtin_expect(redo, false)) {
            float a = -INFINITY, b = -INFINITY;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                a = fmaxf(a, vals_a[j]);
                b = fmaxf(b, vals_b[j]);
            }
            float row_max = fmaxf(a, b) * p.scale_softmax_log2;
            row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffffu, row_max, 1));
            row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffffu, row_max, 2));
            if (!(lane & 3))
                plan.reduction[n_pair * 64 + head] = row_max;
            hs64_scoped_barrier_sync<Hs64BarrierScope::Shared>(12 + 2 * wg + m, 128);
            row_max = fmaxf(row_max, plan.reduction[(1 - n_pair) * 64 + head]);
            const float upper = row_max > maximum ? row_max + 6.f : maximum;
            const float alpha = maximum == -INFINITY ? 0.f : exp2f(maximum - upper);
            maximum = upper;
            current = pack(upper == -INFINITY ? 0.f : upper);
            sum *= alpha;
            if (n_pair == 0 && !(lane & 3))
                plan.factors[32 * wg + 4 * (lane / 4) + 2 * m + side] = alpha;
            hs64_scoped_barrier_sync<Hs64BarrierScope::Shared>(2 + wg, 256);
            if (first != 0) {
                float scale[4];
                bool changed = false;
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    scale[g] = plan.factors[32 * wg + 4 * (lane / 4) + g];
                    changed |= scale[g] != 1.f;
                }
                if (__ballot_sync(0xffffffffu, changed)) {
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
#pragma unroll
                            for (int i = 0; i < 8; ++i)
                                out[r][j][i] *= scale[r * 2 + ((i >> 1) & 1)];
                        }
                    }
                }
            }
        }
        sum += current;
        if (has_next_a)
            next_panel.publish(tid, true);
        pv_panel<kValueLead>(panel_base(bank_a), plan.prob[0], out, wg, pv_warp);
        hs64_scoped_barrier_sync<Hs64BarrierScope::Rendezvous>(1, 512);
        if (has_next_a) {
            const int r = (tid & 255) >> 3;
            next_panel.rope_banks[(tid >> 8) * 256 + r * 8 + ((tid & 7) ^ (r & 7))] = next_panel.reg[2];
        }

        pv_panel<kValueLead>(panel_base(bank_b), plan.prob[1], out, wg, pv_warp);
        if (has_next_a)
            other.publish_second(tid, scratch);
        hs64_scoped_barrier_sync<Hs64BarrierScope::Shared>(0, 512);
    }
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    if ((lane & 3) == 0)
        plan.reduction[n_pair * 64 + head] = sum;
    __ppu_barrier_sync(0, 512, 15u);
    if (n_pair == 0 && (lane & 3) == 0) {
        sum += plan.reduction[64 + head];
        const float lse = sum > 0.f ? logf(sum) + maximum * float(M_LN2) : INFINITY;
        static_cast<float*>(p.softmax_lse_ptr)[int64_t(batch) * p.seqlen_q + 64 * query + head] = lse;
        plan.factors[head] = sum > 0.f ? 1.f / sum : 0.f;
    }
    __ppu_barrier_sync(0, 512, 15u);
    float normalizers[4];
#pragma unroll
    for (int g = 0; g < 4; ++g)
        normalizers[g] = plan.factors[32 * wg + 8 * g + lane / 4];
    if (fused) {
        wi::FusedHs64V32SwaK128Traits::store_fused_output<Output>(p, batch, nullptr, out, normalizers,
                                                                  reinterpret_cast<float*>(storage), pv_warp, lane, wg);
    } else {
        SharedHs64Decode<false>::store_plain_output(p, batch, out, normalizers, pv_warp, lane, wg, query);
    }
}
#endif

__global__ void __launch_bounds__(512, 1, 1) v32_h64_head_split_long_kernel(__grid_constant__ const View p) {
#if ACOMPUTE_VERSION >= 10500
    extern __shared__ char buffer[];
    run(p, buffer);
#endif
}

void launch(const View& p, hggcStream_t stream) {
    auto kernel = &v32_h64_head_split_long_kernel;
    constexpr size_t bytes = 256 * 1024;
    C10_CUDA_CHECK(hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, bytes));
    kernel<<<dim3(p.q_orig, 1, p.b), 512, bytes, stream>>>(p);
    CHECK_CUDA_KERNEL_LAUNCH();
}
} // namespace flashmla::dsa::hs64::v32_split::whole
namespace flashmla::dsa::hs64 {
void run_v32_head_split_long(const Flash_fwd_params& p, hggcStream_t stream) {
    v32_split::View view{};
    static_cast<Flash_fwd_params&>(view) = p;
    v32_split::whole::launch(view, stream);
}
} // namespace flashmla::dsa::hs64
namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn {
void run_v32_head_split_long(const Params& p) {
    auto view = make_fused_hs64_decode_params<false>(OutputParams<true>{p});
    view.d = view.q_row_stride = p.d_qk;
    view.k_row_stride = p.cache_bytes;
    flashmla::dsa::hs64::v32_split::whole::launch(view, p.stream);
}
} // namespace flashmla::fused_norm_rope_attn_rope_cast_fwd::core_attn
