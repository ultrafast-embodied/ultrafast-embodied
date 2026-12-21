// GPU 6 inference only. FlashAttention 2 SM80, same BF16 attention and FP32 scaling.
// The query rows are dense; grouped image keys stay in the original cache.
#include <cuda_runtime.h>
#include "flash.h"
#include "flash_fwd_kernel.h"
using Params=FLASH_NAMESPACE::Flash_fwd_params;
template<class Tile,bool EvenK>
__global__ void dense20(const __grid_constant__ Params p){
    if(blockIdx.x==0) {
        // Each query head receives the original first token value of its KV group.
        int j=threadIdx.x;
        if(j<16) {
            auto src=static_cast<const uint4*>(p.v_ptr)+16*(blockIdx.z/4);
            auto dst=static_cast<uint4*>(p.o_ptr)-512+16*blockIdx.z;
            dst[j]=src[j];
        }
    }
    FLASH_NAMESPACE::compute_attn<Tile,false,false,false,false,false,EvenK,false,false>(p);
}
template<bool Vision,int M,int N,int Warps>
int launch20(Params &p,cudaStream_t stream){
    using Tile=Flash_fwd_kernel_traits<Vision?96:128,M,N,Warps,false,false,cutlass::bfloat16_t>;
    constexpr int smem=Tile::kSmemSize;
    auto rc=cudaFuncSetAttribute(dense20<Tile,!Vision>,cudaFuncAttributeMaxDynamicSharedMemorySize,smem);
    if(rc!=cudaSuccess)return rc;
    dense20<Tile,!Vision><<<dim3((p.seqlen_q+M-1)/M,p.b,p.h),Tile::kNThreads,smem,stream>>>(p);
    return cudaGetLastError();
}
extern "C" int fa23(void*q,void*k,void*v,void*y,void*lse,int type,int code,int qs,int ks,int vs,cudaStream_t stream){
    if(type!=1)return cudaErrorInvalidValue;
    bool vis=type==0;
    Params p{};
    p.q_ptr=q;p.k_ptr=k;p.v_ptr=v;p.o_ptr=static_cast<uint4*>(y)+512;p.softmax_lse_ptr=lse;
    p.b=vis?5:1;p.h=vis?16:32;p.h_k=vis?16:8;
    p.h_h_k_ratio=p.h/p.h_k;
    p.d=p.q_head_stride=p.k_head_stride=p.v_head_stride=p.o_head_stride=vis?72:128;
    p.d_rounded=vis?96:128;
    p.q_row_stride=qs;p.k_row_stride=ks;p.v_row_stride=vs;
    p.o_row_stride=p.h*p.d;
    p.seqlen_q=p.total_q=vis?729:752;p.seqlen_k=vis?729:753;
    p.q_batch_stride=p.seqlen_q*qs;p.k_batch_stride=p.seqlen_k*ks;
    p.v_batch_stride=p.seqlen_k*vs;p.o_batch_stride=p.seqlen_q*p.o_row_stride;
    p.seqlen_q_rounded=p.seqlen_k_rounded=768;
    p.is_bf16=p.is_seqlens_k_cumulative=true;
    p.p_dropout=p.rp_dropout=1.f;
    p.scale_softmax=p.scale_softmax_rp_dropout=vis?float(1.0/sqrt(72.0)):float(1.0/sqrt(128.0));
    p.scale_softmax_log2=p.scale_softmax*M_LOG2E;
    p.window_size_left=p.window_size_right=-1;
    #define BOTH(I,A,B,C) case I:return launch20<false,A,B,C>(p,stream)
    switch(code){
        BOTH(0,128,64,4);
        BOTH(1,64,64,4);
        BOTH(2,128,64,8);
        BOTH(3,64,64,2);
        default:return cudaErrorInvalidValue;
    }
}
