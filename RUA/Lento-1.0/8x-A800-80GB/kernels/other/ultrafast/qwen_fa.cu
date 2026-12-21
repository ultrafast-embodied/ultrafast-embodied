// Fixed Qwen vision and language attention for A800. Instantiate only the SM80
// BF16 forward kernels from FlashAttention 2 (Tri Dao et al., BSD-3-Clause).
#include <cuda_runtime.h>
#include "flash.h"
#include "flash_fwd_kernel.h"

using Params = FLASH_NAMESPACE::Flash_fwd_params;
using VisionTile = Flash_fwd_kernel_traits<96, 128, 64, 4, false, false, cutlass::bfloat16_t>;

__global__ void vision_kernel(const __grid_constant__ Params p) {
    FLASH_NAMESPACE::compute_attn<VisionTile, false, false, false, false, false,
                                  false, false, false>(p);
}

extern "C" int vision_fa_forward(void* q, void* k, void* v, void* out, void* lse,
                                 int value_stride, int rows, cudaStream_t stream) {
    // Observer uses a 20x20 patch grid, Planner uses 32x32. The generic
    // non-even FA2 tile masks the last partial query and key blocks.
    if (rows != 400 && rows != 1024) return cudaErrorInvalidValue;
    const int blocks = (rows + 127) / 128;
    // One fixed frame. Q/K are contiguous after RoPE, V may alias packed QKV.
    Params p{};
    p.q_ptr = q;
    p.k_ptr = k;
    p.v_ptr = v;
    p.o_ptr = out;
    p.softmax_lse_ptr = lse;
    p.b = p.h_h_k_ratio = 1;
    p.h = p.h_k = 16;
    p.d = p.q_head_stride = p.k_head_stride = p.v_head_stride = p.o_head_stride = 72;
    p.q_row_stride = p.k_row_stride = p.o_row_stride = 16 * 72;
    p.v_row_stride = value_stride;
    p.seqlen_q = p.seqlen_k = p.total_q = rows;
    p.seqlen_q_rounded = p.seqlen_k_rounded = blocks * 128;
    p.d_rounded = 96;
    p.is_bf16 = p.is_seqlens_k_cumulative = p.unpadded_lse = true;
    p.p_dropout = p.rp_dropout = 1.f;
    p.scale_softmax = p.scale_softmax_rp_dropout = float(1.0 / sqrt(72.0));
    p.scale_softmax_log2 = p.scale_softmax * M_LOG2E;
    p.window_size_left = p.window_size_right = -1;
    constexpr int smem = VisionTile::kSmemSize;
    auto status = cudaFuncSetAttribute(vision_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (status != cudaSuccess) return status;
    vision_kernel<<<dim3(blocks, 1, 16), VisionTile::kNThreads, smem, stream>>>(p);
    return cudaGetLastError();
}

// FA2 paged-KV arithmetic on our contiguous per-rank KV arena. The active
// length lives on device so the graph works for any prefix or accepted K.
using TextTile = Flash_fwd_kernel_traits<256, 64, 64, 4, false, false, cutlass::bfloat16_t>;

__global__ void text_kernel(const __grid_constant__ Params p) {
    FLASH_NAMESPACE::compute_attn_splitkv<TextTile, true, false, false, false,
                                          true, false, false, false>(p);
}

extern "C" int text_fa(void* q, void* k, void* v, void* out, void* lse,
                       int* used, int* pad, int rows, int capacity, cudaStream_t stream) {
    Params p{};
    p.q_ptr = q;
    p.k_ptr = k;
    p.v_ptr = v;
    p.o_ptr = out;
    p.softmax_lse_ptr = lse;
    p.b = p.h_k = 1;
    p.h = p.h_h_k_ratio = 3;
    p.d = p.d_rounded = p.q_head_stride = p.k_head_stride = p.v_head_stride = p.o_head_stride = 256;
    p.q_row_stride = p.o_row_stride = 768;
    p.k_row_stride = p.v_row_stride = 256;
    p.seqlen_q = p.total_q = rows;
    p.seqlen_k = capacity;
    p.seqlen_q_rounded = (rows + 127) / 128 * 128;
    p.seqlen_k_rounded = (capacity + 127) / 128 * 128;
    p.seqused_k = used;
    p.leftpad_k = pad;
    p.is_bf16 = p.is_seqlens_k_cumulative = p.unpadded_lse = p.is_causal = true;
    p.p_dropout = p.rp_dropout = 1.f;
    p.scale_softmax = p.scale_softmax_rp_dropout = 1.f / 16.f;
    p.scale_softmax_log2 = p.scale_softmax * M_LOG2E;
    p.window_size_left = capacity;
    p.window_size_right = 0;
    p.num_splits = 1;
    constexpr int smem = TextTile::kSmemSize;
    auto status = cudaFuncSetAttribute(text_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (status != cudaSuccess) return status;
    text_kernel<<<dim3((rows + 63) / 64, 1, 3), TextTile::kNThreads, smem, stream>>>(p);
    return cudaGetLastError();
}
