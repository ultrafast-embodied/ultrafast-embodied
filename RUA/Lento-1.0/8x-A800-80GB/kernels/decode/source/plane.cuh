#pragma once
#include "codec.cuh"
namespace planes {
}
// Direct registers for X. Use a scattered, transpose or matched-grid
// indexing, preserving both operands and FP32 dot-product accumulation.
namespace register_gate {
template<int HINT>
__device__ __forceinline__ uint4 load(const uint4* p){
    if constexpr(HINT==0)return *p;
    if constexpr(HINT==1)return __ldcs(p);
    if constexpr(HINT==2)return __ldcg(p);
    uint4 a;
    asm("ld.global.L1::evict_last.v4.u32 {%0,%1,%2,%3},[%4];":
        "=r"(a.x),"=r"(a.y),"=r"(a.z),"=r"(a.w):"l"(p));
    return a;
}
__device__ __forceinline__ void turn(unsigned& a,unsigned& b,int bit,int e){
    bool select=(e&bit)!=0;
    unsigned other=__shfl_xor_sync(0xffffffff,select?a:b,bit,4);
    if(select)a=other;
    else b=other;
}
template<int LOAD,int MAP>
__device__ __forceinline__ uint4 fragment(const bf* p,int e){
    if constexpr(MAP==1){
        const auto* z=reinterpret_cast<const unsigned*>(p)+e;
        return make_uint4(z[0],z[4],z[8],z[12]);
    }else{
        uint4 a=load<LOAD>(reinterpret_cast<const uint4*>(p)+e);
        if constexpr(MAP==2){
            turn(a.x,a.y,1,e);turn(a.z,a.w,1,e);
            turn(a.x,a.z,2,e);turn(a.y,a.w,2,e);
        }else if constexpr(MAP==3){
            turn(a.x,a.z,2,e);turn(a.y,a.w,2,e);
            turn(a.x,a.y,1,e);turn(a.z,a.w,1,e);
        }
        return a;
    }
}
}
namespace planes {
template<int BASE,int L,int U,int W,int P,int MODE,int X,int OCC,int ORDER,int FALL,int WHEN,int BLK>
__global__ __launch_bounds__(P*32,OCC) void gate(const bf* __restrict__ x,const unsigned* __restrict__ wt,bf* __restrict__ out){
    constexpr int M=160/P;
    static_assert(160%P==0 && M%BLK==0);
    int t=threadIdx.x,l=t%32,g=l/4,e=l%4,part=t/32,id=blockIdx.x;
    int k=part*M;
    float4 r={};
    auto input=[&](int j){return register_gate::fragment<X,MODE>(x+g*5120+(k+j)*32,e);};
    #pragma unroll U
    for(int q=0;q<M;q+=BLK){
        Pair pack[BLK];
        uint4 acts[BLK];
        int ix=((k+q)*272+id)*64+l;
        if constexpr(WHEN==0){
            #pragma unroll
            for(int j=0;j<BLK;j++)acts[j]=input(q+j);
        }
        #pragma unroll
        for(int j=0;j<BLK;j++){
            pack[j]=get<L,W,ORDER>(wt,ix+j*272*64,COUNT);
            if constexpr(WHEN==1)acts[j]=input(q+j);
        }
        #pragma unroll
        for(int j=0;j<BLK;j++){
            uint4 a,b;
            if constexpr(WHEN==2)acts[j]=input(q+j);
            expand<BASE,FALL>(pack[j],wt,ix+j*272*64,COUNT,a,b);
            if constexpr(WHEN==3)acts[j]=input(q+j);
            uint4 f=acts[j];
            stripe8::mma8(r,a.x,b.x,a.y,b.y,f.x,f.y);
            stripe8::mma8(r,a.z,b.z,a.w,b.w,f.z,f.w);
        }
    }
    __shared__ float4 partial[P*32];
    partial[t]=r;
    __syncthreads();
    if(!part){
        #pragma unroll
        for(int j=1;j<P;j++){
            float4 v=partial[j*32+l];
            r.x+=v.x;r.y+=v.y;r.z+=v.z;r.w+=v.w;
        }
        #pragma unroll
        for(int z=0;z<2;z++){
            float u=float(__float2bfloat16(z?r.y:r.x));
            float v=float(__float2bfloat16(z?r.w:r.z));
            float a=u/(1.f+expf(-u));
            int col=8*id+g;
            out[(col/32*8+2*e+z)*32+packed_x8::index(col%32)]=__float2bfloat16(a*v);
        }
    }
}
}
