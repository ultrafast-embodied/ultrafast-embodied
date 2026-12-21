// SM80 Molmo kernels for a shared BF16 residual, QKV and MLP path.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <type_traits>
namespace m10 {
using b=__nv_bfloat16;
using b2=__nv_bfloat162;
using U=unsigned;
struct __align__(8) P {b2 x,y;};
__device__ __forceinline__ P add(P a,P b) {return {__hadd2_rn(a.x,b.x),__hadd2_rn(a.y,b.y)};}
__device__ __forceinline__ P mul(P a,P b) {return {__hmul2_rn(a.x,b.x),__hmul2_rn(a.y,b.y)};}
__device__ __forceinline__ P rescale(P a,float f,P w) {
    auto x=__bfloat1622float2(a.x),y=__bfloat1622float2(a.y);
    P z={__floats2bfloat162_rn(x.x*f,x.y*f),__floats2bfloat162_rn(y.x*f,y.y*f)};
    return mul(z,w);
}
__device__ __forceinline__ void sq(float(&s)[4],P a) {
    auto x=__bfloat1622float2(a.x),y=__bfloat1622float2(a.y);
    s[0]+=__fmul_rn(x.x,x.x);s[1]+=__fmul_rn(x.y,x.y);
    s[2]+=__fmul_rn(y.x,y.x);s[3]+=__fmul_rn(y.y,y.y);
}
__device__ __forceinline__ float scalar(float(&s)[4]) {return ((s[0]+s[1])+s[2])+s[3];}
template<int D>
__device__ __forceinline__ float inv(float v) {
    #pragma unroll
    for(int k=16;k;k>>=1)v+=__shfl_down_sync(0xffffffff,v,k);
    return rsqrtf(__fmul_rn(__shfl_sync(0xffffffff,v,0),1.f/D)+1.e-6f);
}
// Match T exactly. Retain all BF16 intermediates in registers. T is the
// original vector reduction width, including the single-warp prefill case.
template<int T,int THREADS>
__global__ void norm(const P* input,const P* skip,const P* w,P* out,P* norm) {
    constexpr int N=1024/T;
    int t=threadIdx.x,base=blockIdx.x*1024+t;
    P reg[N],weight[N]; float acc[4]={};
    #pragma unroll
    for(int i=0;i<N;i++){
        int j=base+i*T;
        weight[i]=w[t+i*T];
        reg[i]=skip?add(input[j],skip[j]):input[j];
        sq(acc,reg[i]);
        if(skip)out[j]=reg[i];
    }
    float v=scalar(acc),factor;
    if constexpr(T==32)factor=inv<4096>(v);
    else {
        __shared__ float sums[T];
        sums[t]=v;
        __syncthreads();
        if(t<THREADS){
            float stack[T/THREADS];
            #pragma unroll
            for(int i=0;i<T/THREADS;i++)stack[i]=sums[t+i*THREADS];
            #pragma unroll
            for(int gap=T/(2*THREADS);gap>0;gap/=2) {
                #pragma unroll
                for(int i=0;i<gap;i++)stack[i]+=stack[i+gap];
            }
            v=stack[0];
        }
        #pragma unroll
        for(int k=THREADS/2;k>=32;k>>=1){
            if(t>=k&&t<2*k)sums[t]=v;
            __syncthreads();
            if(t<k)v+=sums[t+k];
        }
        if(t<32){
            float s=inv<4096>(v);
            if(!t)sums[0]=s;
        }
        __syncthreads();
        factor=sums[0];
    }
    #pragma unroll
    for(int i=0;i<N;i++){
        int z=(base+i*T)*2;
        int column=(z&~15)|((z&3)<<2)|((z>>2)&3);
        P tmp=rescale(reg[i],factor,weight[i]);
        reinterpret_cast<b2*>(norm)[column]=tmp.x;
        reinterpret_cast<b2*>(norm)[column+4]=tmp.y;
    }
}

}
using namespace m10;
extern "C" int norm30(const P*x,const P*s,const P*w,P*res,P*out,int n,int algo,cudaStream_t st) {
    #define CALL(T,U) norm<T,U><<<n,T,0,st>>>(x,s,w,res,out)
    #define CASE(I,U) case I:if(n==1){CALL(512,U);}else if(n==2){CALL(256,U);}else return -2;break
    switch(algo){
        CASE(1,32);CASE(2,64);CASE(3,128);CASE(4,256);
        default:return -1;
    }
    return cudaGetLastError();
}
