// Fixed Qwen vision and language attention for A800. Instantiate only the SM80
// BF16 forward kernels from FlashAttention 2 (Tri Dao et al., BSD-3-Clause).
#include <cuda_runtime.h>
#include "flash.h"
#include "flash_fwd_kernel.h"

using Params = FLASH_NAMESPACE::Flash_fwd_params;
// FA2 paged-KV arithmetic on our contiguous per-rank KV arena. The active
// length lives on device so the graph works for any prefix or accepted K.
using TextTile = Flash_fwd_kernel_traits<256, 128, 64, 8, false, false, cutlass::bfloat16_t>;


// Count from the longest group of causal tiles to the shortest. Reorder
// only the independent CTAs, preserving all FA2 tile arithmetic.
__global__ void text_kernel(const __grid_constant__ Params p,int mode) {
    int pos=blockIdx.x+gridDim.x*blockIdx.z;
    int m=mode==1?int(blockIdx.x):pos/3;
    int head=mode==1?int(blockIdx.z):pos%3;
    if(mode!=3)m=gridDim.x-1-m;
    FLASH_NAMESPACE::compute_attn_1rowblock_splitkv<TextTile,true,false,false,false,
                  true,false,false,false>(p,0,head,m,0,1);
}
extern "C" int text_fa(void* q, void* k, void* v, void* out, void* lse,
                       int* used, int* pad, int rows, int capacity, cudaStream_t stream,int mode) {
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
    text_kernel<<<dim3((rows + 127) / 128, 1, 3), TextTile::kNThreads, smem, stream>>>(p,mode);
    return cudaGetLastError();
}
