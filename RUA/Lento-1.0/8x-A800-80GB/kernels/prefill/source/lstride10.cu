// Modified for the D010 TP8 Prefill path.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
using bf=__nv_bfloat16;
// Copyright 2026 The RUAInfer Authors.
// Copyright contributors to the vLLM project
// SPDX-License-Identifier: Apache-2.0
// Fixed BF16 adaptations of vLLM's layers/fused_qk_norm_rope.py,
// layers/activation.py and layers/layernorm.py. No vLLM runtime or ABI.

#include <type_traits>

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


}
__device__ float sumwarp(float x){
 #pragma unroll
 for(int k=16;k;k>>=1)x+=__shfl_xor_sync(0xffffffff,x,k);
 return x;
}
// Copyright 2026 The RUAInfer Authors.
// Copyright contributors to the vLLM project
// SPDX-License-Identifier: Apache-2.0
// Adapted from vLLM fused_gdn_prefill_post_conv.py. Include the 4-tap
// convolution and store FP32 inverse norms, not rounded normalized Q/K.


// vLLM causal_conv1d_{fn,update} multiplies BF16 operands, then adds
// each product to an FP32 accumulator. SiLU precedes the final cast.
__device__ __forceinline__ float conv_product(float x,float w){
    return float(__float2bfloat16(x*w));
}

template<bool Rolling>
__global__ void prefill_gdn(const bf* x,const float* kernel,const float* A,
 const float* bias,const bf* hist,bf* mixed,float* decay,float* beta,float* inv){
    int t=blockIdx.y;
    int lane=threadIdx.x;
    int i=blockIdx.x*128+lane;
    float4 w=reinterpret_cast<const float4*>(kernel)[i];
    float v=0;
    #pragma unroll
    for(int j=0;j<4;j++){
        int p=t-3+j;
        float a=p>=0?float(x[p*2112+i]):(hist?float(hist[(p+3)*1280+i]):0.f);
        v+=conv_product(a,reinterpret_cast<float*>(&w)[j]);
    }
    bf b=__float2bfloat16(v/(1.f+expf(-v)));
    mixed[t*1280+i]=b;
    if constexpr(Rolling)return;
    if(blockIdx.x<4){
        __shared__ float squares[128];
        squares[lane]=float(b)*float(b);
        __syncthreads();
        if(lane<32){
            float sum=0;
            #pragma unroll
            for(int j=0;j<4;j++)sum+=squares[4*lane+j];
            float norm=rsqrtf(sumwarp(sum)+1.e-6f);
            if(!lane)inv[t*4+blockIdx.x]=norm;
        }
    }else if(i>=512 && i<518){
        int h=i-512;
        beta[t*6+h]=1.f/(1.f+expf(-float(x[t*2112+2048+h])));
        float z=float(x[t*2112+2054+h])+bias[h];
        decay[t*6+h]=expf(A[h]*(z>20.f?z:log1pf(expf(z))));
    }
}


extern "C" int conv2112(bf* x,float* kernel,float* A,float* bias,bf* hist,
 bf* mixed,float* decay,float* beta,float* inv,int n,cudaStream_t st){
    if(hist) prefill_gdn<true><<<dim3(10,n),128,0,st>>>(x,kernel,A,bias,hist,mixed,decay,beta,inv);
    else prefill_gdn<false><<<dim3(10,n),128,0,st>>>(x,kernel,A,bias,hist,mixed,decay,beta,inv);
    return cudaGetLastError();
}
// Each warp reduces the same four adjacent BF16 squares per lane as inverse_rms.
__global__ void gated2112(const uint2* x,const uint2* w,const uint2* z,uint2* out){
    int tid=blockDim.x*blockIdx.x+threadIdx.x;
    int row=tid>>5;
    uint2 in=x[tid],weight=w[tid%32],gate=z[(row/6)*528+tid%192],result;
    float a[4],sum=0;
    #pragma unroll
    for(int k=0;k<4;k++){
        a[k]=float(reinterpret_cast<bf*>(&in)[k]);
        sum+=a[k]*a[k];
    }
    #pragma unroll
    for(int gap=16;gap;gap/=2)sum+=__shfl_down_sync(0xffffffff,sum,gap);
    float inv=rsqrtf(__fmul_rn(__shfl_sync(0xffffffff,sum,0),1.f/128)+1.e-6f);
    #pragma unroll
    for(int j=0;j<4;j++){
        float h=a[j]*inv*float(reinterpret_cast<bf*>(&weight)[j]);
        float g=float(reinterpret_cast<bf*>(&gate)[j]);
        reinterpret_cast<bf*>(&result)[j]=__float2bfloat16(h*(g*(1.f/(1.f+expf(-g)))));
    }
    out[tid]=result;
}
extern "C" int gate2112(uint2* x,uint2* w,uint2* z,uint2* out,int n,cudaStream_t st){
    if(n%256)return cudaErrorInvalidValue;
    gated2112<<<n*192/256,256,0,st>>>(x,w,z,out);
    return cudaGetLastError();
}
