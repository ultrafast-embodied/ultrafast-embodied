// Copyright 2026 The RUAInfer Authors.
// Copyright contributors to the vLLM project
// SPDX-License-Identifier: Apache-2.0
// Fixed BF16 adaptations of vLLM's layers/fused_qk_norm_rope.py,
// layers/activation.py and layers/layernorm.py. No vLLM runtime or ABI.
#pragma once

#include "vectorx.cuh"
namespace lento_ops {
// Keep the vector-of-four and reduction tree used by the existing CUDA
// float32 mean. The BF16 squares are exactly representable in float32.
template<int D, int T>
__device__ float inverse_rms(const bf* x){
    int t=threadIdx.x;
    float sums[4]={};
    #pragma unroll
    for(int i=t*4;i<D;i+=4*T){
        #pragma unroll
        for(int j=0;j<4;j++){
            float a=float(x[i+j]);
            sums[j]+=a*a;
        }
    }
    float v=sums[0]+sums[1]+sums[2]+sums[3];
    if constexpr(T>32){
        __shared__ float sum[T];
        sum[t]=v;
        #pragma unroll
        for(int gap=T/2;gap>=32;gap/=2){
            __syncthreads();
            if(t<gap)sum[t]=v+=sum[t+gap];
        }
    }
    if(t<32){
        #pragma unroll
        for(int gap=16;gap;gap/=2)v+=__shfl_down_sync(0xffffffff,v,gap);
    }
    if constexpr(T==32)return rsqrtf(__fmul_rn(__shfl_sync(0xffffffff,v,0),1.f/D)+1.e-6f);
    __shared__ float scale;
    if(!t)scale=rsqrtf(__fmul_rn(v,1.f/D)+1.e-6f);
    __syncthreads();
    return scale;
}

template<int D,int T,int Threads>
__device__ void finish_norm(bf* tile,const void* w,bf* out,int base){
    __shared__ float reduced[T];
    int t=threadIdx.x;
    __syncthreads();
    if(t<T){
        float sums[4]={};
        #pragma unroll
        for(int i=t*4;i<D;i+=4*T){
            #pragma unroll
            for(int j=0;j<4;j++){
                float a=float(tile[i+j]);
                sums[j]+=a*a;
            }
        }
        reduced[t]=sums[0]+sums[1]+sums[2]+sums[3];
    }
    #pragma unroll
    for(int gap=T/2;gap>=32;gap/=2){
        __syncthreads();
        if(t<gap)reduced[t]+=reduced[t+gap];
    }
    __syncthreads();
    if(t<32){
        float sum=reduced[t];
        #pragma unroll
        for(int gap=16;gap;gap/=2)sum+=__shfl_down_sync(0xffffffff,sum,gap);
        if(t==0)reduced[0]=rsqrtf(__fmul_rn(sum,1.f/D)+1.e-6f);
    }
    __syncthreads();
    float inv=reduced[0];
    #pragma unroll
    for(int j=t;j<D;j+=Threads){
        float x=float(tile[j])*inv;
        if constexpr(D==5120)out[base+j]=__float2bfloat16(x*static_cast<const float*>(w)[j]);
        else out[base+j]=__float2bfloat16(x)*static_cast<const bf*>(w)[j];
    }
}

// Gemma uses a precomputed FP32 (1 + weight). Molmo explicitly rounds
// the normalized activation before multiplication by its BF16 scale.
template<int D,int T>
__global__ void residual_norm(const bf* in,const bf* skip,const void* w,bf* residual,bf* out){
    int base=blockIdx.x*D;
    __shared__ bf tile[D];
    // Cooperative I/O over all lanes, with a separate reduction width
    // matching the eager mean even for one or eight tokens.
    int t=threadIdx.x;
    #pragma unroll
    for(int j=t;j<D;j+=512){
        bf a=in[base+j];
        if(skip){
            a=__hadd(a,skip[base+j]);
            residual[base+j]=a;
        }
        tile[j]=a;
    }
    finish_norm<D,T,512>(tile,w,out,base);
}

template<int D, int T>
__global__ void qk_rope(const bf* q,const bf* k,const void* qw,const void* kw,
                       const bf* cos,const bf* sin,bf* qo,bf* ko,const bf* v,bf* vo,const int64_t* slots,int kthreads){
    constexpr int Q=D==256?3:32, K=D==256?1:8, R=D==256?64:128;
    int row=blockIdx.x/(Q+K),head=blockIdx.x%(Q+K);
    bool key=head>=Q;
    if(key)head-=Q;
    int stride=D==256?2048:(key?1024:4096);
    const bf* x=(key?k:q)+row*stride+head*(D==256?512:128);
    const void* w=key?kw:qw;
    // A single request has contiguous [token, kv_head, dim] slots.
    // Write rotated K and unmodified V directly, including verification rows.
    int slot=key && slots ? int(slots[row]) : row;
    bf* dst=(key?ko:qo)+(slot*(key?K:Q)+head)*D;
    if(key && vo){
        const bf* src=v+row*stride+head*D;
        bf* out=vo+(slot*K+head)*D;
        for(int i=threadIdx.x;i<D/2;i+=T){
            reinterpret_cast<__nv_bfloat162*>(out)[i]=
                reinterpret_cast<const __nv_bfloat162*>(src)[i];
        }
    }
    float inv;
    if constexpr(D==256 && T==64){
        if(!key && kthreads==32){
            if(threadIdx.x>=32)return;
            inv=inverse_rms<256,32>(x);
        }else inv=inverse_rms<D,T>(x);
    }else inv=inverse_rms<D,T>(x);
    // NeoX rotation. Round both products as in the original eager graph.
    int step=(D==256 && !key)?kthreads:T;
    for(int i=threadIdx.x;i<D/2;i+=step){
        int j=i<R/2?i:i+R/2;
        int h=i<R/2?i+R/2:i+D/2;
        bf a,b;
        if constexpr(D==256){
            a=__float2bfloat16(float(x[j])*inv*static_cast<const float*>(w)[j]);
            b=__float2bfloat16(float(x[h])*inv*static_cast<const float*>(w)[h]);
        }else{
            a=__float2bfloat16(float(x[j])*inv)*static_cast<const bf*>(w)[j];
            b=__float2bfloat16(float(x[h])*inv)*static_cast<const bf*>(w)[h];
        }
        if(i<R/2){
            dst[j]=__hsub(__hmul(a,cos[row*R+j]),__hmul(b,sin[row*R+j]));
            dst[h]=__hadd(__hmul(b,cos[row*R+h]),__hmul(a,sin[row*R+h]));
        }else{dst[j]=a;dst[h]=b;}
    }
}

__global__ void silu_mul(const bf* gate,const bf* up,bf* out,int d,int stride){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int off=(i/d)*stride+i%d;
    float x=float(gate[off]);
    out[i]=__float2bfloat16(x/(1.f+expf(-x)))*up[off];
}
} // namespace lento_ops

extern "C" int rms_add(bf* x,bf* skip,void* w,bf* residual,bf* out,int n,int d,cudaStream_t st){
    #define LAUNCH(D,T) lento_ops::residual_norm<D,T><<<n,512,0,st>>>(x,skip,w,residual,out)
    #define WIDTH(D) if(n>=16){LAUNCH(D,32);}else if(n>=8){LAUNCH(D,64);}else if(n>=4){LAUNCH(D,128);}else if(n>=2){LAUNCH(D,256);}else{LAUNCH(D,512);}
    if(d==5120){WIDTH(5120)}else if(d==4096){WIDTH(4096)}else return cudaErrorInvalidValue;
    #undef WIDTH
    #undef LAUNCH
    return cudaGetLastError();
}
extern "C" int rotary_cache(bf* q,bf* k,void* qw,void* kw,bf* cos,bf* sin,bf* qo,bf* ko,bf* v,bf* vo,int64_t* slots,int n,int d,cudaStream_t st){
    #define ROT(D,T,H,Q) lento_ops::qk_rope<D,T><<<n*H,T,0,st>>>(q,k,qw,kw,cos,sin,qo,ko,v,vo,slots,Q)
    if(d==128){ROT(128,32,40,32);}
    else if(d==256 && n>=16){ROT(256,32,4,32);}
    else if(d==256){ROT(256,64,4,n*3>=16?32:64);}
    else return cudaErrorInvalidValue;
    #undef ROT
    return cudaGetLastError();
}
extern "C" int swiglu(bf* gate,bf* up,bf* out,int n,int d,int stride,cudaStream_t st){
    if(d%128)return cudaErrorInvalidValue;
    lento_ops::silu_mul<<<n*d/128,128,0,st>>>(gate,up,out,d,stride);
    return cudaGetLastError();
}

// vLLM qwen3_dflash2._grouped_conv for exactly one eight-position block.
// Two taps, 320 groups of 16 channels. Delta is one side of [8,2,2,320].
__global__ void draft_mix(const bf* x,const bf* delta,const bf* base,const bf* skip,bf* out){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int t=i/5120, j=i%5120;
    const bf* c=delta+t*1280+j/16;
    bf a=__hadd(base[j],c[0]), b=__hadd(base[5120+j],c[320]);
    bf v=__hadd(__hmul(a,x[i]),__hmul(b,t?x[i-5120]:__float2bfloat16(0.f)));
    out[i]=skip?__hadd(v,skip[i]):v;
}
extern "C" int grouped_conv(bf* x,bf* delta,bf* base,bf* skip,bf* out,cudaStream_t st){
    draft_mix<<<160,256,0,st>>>(x,delta,base,skip,out);
    return cudaGetLastError();
}

// Preserve the target model's two BF16 rounding points before the SiLU gate.
// All four elements needed by each RMS lane are reused in registers.
__global__ void gated_rms(const bf* x,const bf* w,const bf* z,bf* out){
    int lane=threadIdx.x,row=blockIdx.x;
    int i=row*32+lane;
    uint2 q=reinterpret_cast<const uint2*>(x)[i];
    uint2 weights=reinterpret_cast<const uint2*>(w)[lane];
    float a[4],s[4],g[4];
    uint2 gate=reinterpret_cast<const uint2*>(z)[i];
    #pragma unroll
    for(int j=0;j<4;j++){
        a[j]=float(reinterpret_cast<bf*>(&q)[j]);
        s[j]=a[j]*a[j];
        float b=float(reinterpret_cast<bf*>(&gate)[j]);
        g[j]=b/(1.f+expf(-b));
    }
    float v=s[0]+s[1]+s[2]+s[3];
    #pragma unroll
    for(int gap=16;gap;gap/=2)v+=__shfl_down_sync(0xffffffff,v,gap);
    float inv=rsqrtf(__fmul_rn(__shfl_sync(0xffffffff,v,0),1.f/128)+1.e-6f);
    uint2 result;
    #pragma unroll
    for(int j=0;j<4;j++){
        bf b=__hmul(__float2bfloat16(a[j]*inv),reinterpret_cast<bf*>(&weights)[j]);
        reinterpret_cast<bf*>(&result)[j]=__float2bfloat16(float(b)*g[j]);
    }
    int col=lane*4;
    reinterpret_cast<unsigned*>(out)[packed_x8::post_index(row/6,(row%6)*128+col)/2]=result.x;
    reinterpret_cast<unsigned*>(out)[packed_x8::post_index(row/6,(row%6)*128+col+2)/2]=result.y;
}
extern "C" int gdn_norm(bf* x,bf* w,bf* z,bf* out,int n,cudaStream_t st){
    gated_rms<<<6*n,32,0,st>>>(x,w,z,out);
    return cudaGetLastError();
}

// Qwen3 DFlash precompute_and_store_context_kv and proposal attention.
// One warp per head. Context rows contain 5 pairs of KV projections.
// Proposal rows contain Q0..3, K and V for just one layer.
template<bool proposal>
__global__ void draft_rotary(const bf* projection,const bf* qw,const bf* kw,
                             const bf* rope,const int64_t* pos,bf* cache,bf* q,
                             int capacity,int rope_stride){
    int row=blockIdx.x/5, head=blockIdx.x%5, t=threadIdx.x;
    bool key=!proposal || head==4;
    int layer=proposal?0:head;
    int slot=int(pos[row]);
    const bf* x=projection+(proposal ? row*768+head*128 : row*1280+layer*256);
    const bf* w=key ? kw+layer*128 : qw;
    const bf* c=rope+slot*128;
    const bf* s=c+rope_stride;
    bf* dst;
    if(key){
        dst=cache+(2*layer*capacity+slot)*128;
        reinterpret_cast<uint2*>(dst+capacity*128)[t]=
            reinterpret_cast<const uint2*>(x+128)[t];
    }else dst=q+(row*4+head)*128;
    float inv=lento_ops::inverse_rms<128,32>(x);
    #pragma unroll
    for(int i=t;i<64;i+=32){
        bf a=__float2bfloat16(float(x[i])*inv*float(w[i]));
        bf b=__float2bfloat16(float(x[i+64])*inv*float(w[i+64]));
        dst[i]=__hsub(__hmul(a,c[i]),__hmul(b,s[i]));
        dst[i+64]=__hadd(__hmul(b,c[i+64]),__hmul(a,s[i+64]));
    }
}

extern "C" int draft_cache(bf* x,bf* qw,bf* kw,bf* rope,int64_t* pos,bf* cache,
                           bf* q,int n,int capacity,int stride,cudaStream_t st){
    if(q)draft_rotary<true><<<5*n,32,0,st>>>(x,qw,kw,rope,pos,cache,q,capacity,stride);
    else draft_rotary<false><<<5*n,32,0,st>>>(x,qw,kw,rope,pos,cache,q,capacity,stride);
    return cudaGetLastError();
}



#include "normal.cuh"
#include "pv8.cuh"

#include "mma8.cuh"





#include "ordered.cuh"

#include "panel.cuh"
#include "natural.cuh"
