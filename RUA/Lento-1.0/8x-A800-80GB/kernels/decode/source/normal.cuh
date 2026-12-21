// Scores outside the causal prefix already have zero mass. This kernel
// can be driven by pos[7] on the device without a host synchronization.
#pragma once
namespace context_norm {
#define LENTO_NEG_INFINITY (-__int_as_float(0x7f800000))
template<bool MAX,int ORDER>
__device__ __forceinline__ float reduce32(float a){
    #pragma unroll
    for(int i=0;i<5;i++){
        int gap=(ORDER&1)?(1<<i):(16>>i);
        float b=__shfl_xor_sync(0xffffffff,a,gap);
        a=MAX?fmaxf(a,b):a+b;
    }
    return a;
}
template<int N,bool MAX,int ORDER>
__device__ __forceinline__ float reduce(float a,float* shared){
    int tid=threadIdx.x, lane=tid%32, w=tid/32;
    a=reduce32<MAX,ORDER>(a);
    if(!lane)shared[w]=a;
    __syncthreads();
    a=lane<N/32?shared[lane]:(MAX?LENTO_NEG_INFINITY:0.f);
    return reduce32<MAX,(ORDER>>1)>(a);
}
template<bool APPROX>
__device__ __forceinline__ float exponential(float z){
    if constexpr(APPROX)return __expf(z);
    else return expf(z);
}
template<int DIV>
__device__ __forceinline__ float scale(float z,float denom){
    if constexpr(DIV==0)return z/denom;
    else if constexpr(DIV==1)return z*(1.f/denom);
    else if constexpr(DIV==2)return __fdividef(z,denom);
    else {
        // The normalizer is common to all elements of this FP32 row.
        float inv=__fdiv_rn(1.f,denom);
        float q=__fmul_rn(z,inv);
        float residual=__fmaf_rn(-q,denom,z);
        return __fmaf_rn(residual,inv,q);
    }
}
#undef LENTO_NEG_INFINITY
}
