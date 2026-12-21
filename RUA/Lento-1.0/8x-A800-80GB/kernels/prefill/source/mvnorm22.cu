// Independent specialization for Molmo vision, BF16 5*729 rows x 1152.
// Reference operation order: PyTorch 2.13, ATen/native/cuda/layer_norm_kernel.cu
// https://github.com/pytorch/pytorch/blob/v2.13.0/aten/src/ATen/native/cuda/layer_norm_kernel.cu
#include <cuda_runtime.h>
#include <cuda_bf16.h>
using B=__nv_bfloat16;
struct Pair {float mu,ss;};
union alignas(8) Quad {uint2 raw;B v[4];__device__ Quad(){}};
__device__ __forceinline__ Pair step(Pair a,float x,int j,int mode){
    float d=x-a.mu;
    a.mu=(mode&4)?a.mu+__fmul_rn(d,1.f/float(j)):fmaf(d,1.f/float(j),a.mu);
    a.ss=(mode&2)?a.ss+__fmul_rn(d,x-a.mu):fmaf(d,x-a.mu,a.ss);
    return a;
}
template<int MODE>
__device__ __forceinline__ Pair merge(Pair lo,Pair hi,float nl,float nh){
    float rcp=1.f/(nl+nh);
    float l=nl*rcp,r=nh*rcp;
    float mean=(MODE&1)?fmaf(l,lo.mu,r*hi.mu):fmaf(r,hi.mu,l*lo.mu);
    float diff=lo.mu-hi.mu;
    float ss=lo.ss+hi.ss;
    float f=diff*diff*nh;return {mean, (MODE&16)?(ss+__fmul_rn(f,l)):fmaf(f,l,ss)};
}
__device__ __forceinline__ Pair other(Pair a,int off){
    return {__shfl_down_sync(0xffffffff,a.mu,off),__shfl_down_sync(0xffffffff,a.ss,off)};
}
template<int MODE,bool RESID>
__global__ void norm20(const uint2* __restrict__ x,const uint2* __restrict__ skip,
        const uint2* __restrict__ g,const uint2* __restrict__ b,uint2* __restrict__ h,uint2* __restrict__ y){
    int t=threadIdx.x, warp=t/32, i=blockIdx.x*288+t;
    __shared__ Pair data[4];
    Quad val[3],weight[3],bias[3];
    Pair stat={0.f,0.f};
    #pragma unroll
    for(int k=0;k<3;k++){
        if(k==2 && warp)break;
        int j=t+128*k;
        val[k].raw=x[i+128*k];
        weight[k].raw=g[j]; bias[k].raw=b[j];
        if constexpr(RESID){
            Quad s;s.raw=skip[i+128*k];
            #pragma unroll
            for(int q=0;q<4;q++)val[k].v[q]=B(float(val[k].v[q])+float(s.v[q]));
            h[i+128*k]=val[k].raw;
        }
        #pragma unroll
        for(int q=0;q<4;q++)stat=step(stat,float(val[k].v[q]),4*k+q+1,MODE);
    }
    #pragma unroll
    for(int s=16;s;s/=2){
        Pair z=other(stat,s);
        float n=(warp==0?192.f:128.f)/s;
        float d=stat.mu-z.mu;
        stat={fmaf(z.mu,0.5f,0.5f*stat.mu),fmaf(d*d*n,0.5f,stat.ss+z.ss)};
    }
    if(t%32==0)data[warp]=stat;
    __syncthreads();
    if(warp==0){
        Pair p=data[t%4];
        #pragma unroll
        for(int s=2;s;s/=2){
            float n=512.f/s;
            p=merge<MODE>(p,other(p,s),n+(t==0?128.f:0.f),n);
        }
        if(!t)data[0]={p.mu,rsqrtf(((MODE&8)?p.ss*(1.f/1152.f):__fdiv_rn(p.ss,1152.f))+1.e-6f)};
    }
    __syncthreads();
    auto u=data[0];
    #pragma unroll
    for(int k=0;k<3;k++){
        if(k==2 && warp)break;
        Quad out;
        #pragma unroll
        for(int q=0;q<4;q++){
            float f=(float(val[k].v[q])-u.mu)*u.ss;
            float w=weight[k].v[q],a=bias[k].v[q];
            out.v[q]=B(fmaf(w,f,a));
        }
        y[i+128*k]=out.raw;
    }
}
extern "C" int vision20(const uint2*x,const uint2*skip,const uint2*g,const uint2*b,uint2*h,uint2*y,int code,cudaStream_t st){
    #define K(N) case N: if(skip) norm20<N,true><<<3645,128,0,st>>>(x,skip,g,b,h,y); else norm20<N,false><<<3645,128,0,st>>>(x,skip,g,b,h,y);break
    switch(code){
        K(0);K(1);K(2);K(3);K(4);K(5);K(6);K(7);K(8);K(9);K(10);K(11);K(12);K(13);K(14);K(15);K(16);K(17);K(18);K(19);K(20);K(21);K(22);K(23);K(24);K(25);K(26);K(27);K(28);K(29);K(30);K(31);
        default:return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
