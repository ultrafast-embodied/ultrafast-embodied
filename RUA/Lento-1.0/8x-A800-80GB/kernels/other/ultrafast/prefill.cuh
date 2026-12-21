// Copyright 2026 The RUAInfer Authors.
// Copyright contributors to the vLLM project
// SPDX-License-Identifier: Apache-2.0
// Adapted from vLLM fused_gdn_prefill_post_conv.py. Include the 4-tap
// convolution and store FP32 inverse norms, not rounded normalized Q/K.
#pragma once

// vLLM causal_conv1d_{fn,update} multiplies BF16 operands, then adds
// each product to an FP32 accumulator. SiLU precedes the final cast.
__device__ __forceinline__ float conv_product(float x,float w){
    return float(__float2bfloat16(x*w));
}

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
        float a=p>=0?float(x[p*2060+i]):(hist?float(hist[(p+3)*1280+i]):0.f);
        v+=conv_product(a,reinterpret_cast<float*>(&w)[j]);
    }
    bf b=__float2bfloat16(v/(1.f+expf(-v)));
    mixed[t*1280+i]=b;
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
        beta[t*6+h]=1.f/(1.f+expf(-float(x[t*2060+2048+h])));
        float z=float(x[t*2060+2054+h])+bias[h];
        decay[t*6+h]=expf(A[h]*(z>20.f?z:log1pf(expf(z))));
    }
}

extern "C" int prepare_prefill_fp32(bf* x,float* kernel,float* A,float* bias,bf* hist,
 bf* mixed,float* decay,float* beta,float* inv,int n,cudaStream_t st){
    prefill_gdn<<<dim3(10,n),128,0,st>>>(x,kernel,A,bias,hist,mixed,decay,beta,inv);
    return cudaGetLastError();
}
