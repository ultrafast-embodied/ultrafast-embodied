
namespace reads8 {
template<int MODE>
__device__ __forceinline__ uint4 vector(const uint4* __restrict__ p){
    if constexpr(MODE==0)return *p;
    if constexpr(MODE==1)return __ldcs(p);
    if constexpr(MODE==2)return __ldcg(p);
    uint4 a;
    if constexpr(MODE==3){
        asm("ld.global.L1::evict_last.v4.u32 {%0,%1,%2,%3},[%4];":
            "=r"(a.x),"=r"(a.y),"=r"(a.z),"=r"(a.w):"l"(p));
    }else if constexpr(MODE==4){
        asm("ld.global.L1::evict_first.L2::128B.v4.u32 {%0,%1,%2,%3},[%4];":
            "=r"(a.x),"=r"(a.y),"=r"(a.z),"=r"(a.w):"l"(p));
    }else{
        asm("ld.global.L2::128B.v4.u32 {%0,%1,%2,%3},[%4];":
            "=r"(a.x),"=r"(a.y),"=r"(a.z),"=r"(a.w):"l"(p));
    }
    return a;
}
template<int K,int A>
__device__ __forceinline__ int location(int g,int j,int i=0){
    return (((g/A)*(K/32)+j)*A+g%A)*32+i;
}
template<int K,int A>
__device__ __forceinline__ int write_index(int g,int c){
    return location<K,A>(g,c/32,packed_x8::index(c%32));
}
}
// Allocate one warp per eight output channels of one native split.
// This doubles the available memory warps, at the cost of loading the
// activations twice. The second group of eight MMA outputs is unused.
#pragma once
// Each output pair is sent while finalizing the local BF16 contraction.
// The exchange still performs all cross-device waits and the full reduction.
// Two adjacent projection channels belong to the same four-row lane group.
namespace ship8 {
struct Packet { U64 *p0,*p1; unsigned s0,s1; };
__device__ __forceinline__ Packet address(void*,int,int,int,void* self=nullptr);
__device__ __forceinline__ void publish(Packet,unsigned,unsigned);
__device__ __forceinline__ void send_pair(Packet p,int col,float x,float y) {
    unsigned v0=__bfloat16_as_ushort(__float2bfloat16(x));
    unsigned v1=__bfloat16_as_ushort(__float2bfloat16(y));
    unsigned both=v0|(v1<<16);
    unsigned q=__shfl_xor_sync(0xffffffff,both,4);
    if(!(col&1))publish(p,(both&65535)|(q<<16),(both>>16)|(q&0xffff0000));
}
}

namespace halves {
template<int K,int N,int P,int U,bool GATE,bool ROUND_PARTS,int TILES,int STEP,
         int GROUPS,bool STREAM,int PREP,int ACT,bool SINGLE,bool XP=false,bool YP=false,int LAYOUT=0,int XA=1,int WA=0,int XC=0,int YA=1>
__global__ void contract(const bf* __restrict__ x,const bf* __restrict__ wt,bf* __restrict__ y,
              void* mail=nullptr,int rank=0,void* self=nullptr,const float* kernel=nullptr,const float* A=nullptr,const float* bias=nullptr,
              bf* hist=nullptr,const int* control=nullptr,bf* mixed=nullptr,float* decay=nullptr,float* beta=nullptr){
    static_assert(GROUPS==1 && (!GATE || !SINGLE));
    constexpr int chunks=K/32;
    int t=threadIdx.x,l=t%32,g=l/4,e=l%4;
    int part=(t/32)%P, halfid=SINGLE?(blockIdx.x%2):t/(32*P);
    int tile=SINGLE?(blockIdx.x/2):blockIdx.x;
    int lo=tile*(GATE?8:16)+g+halfid*(GATE?N:8);
    ship8::Packet dest;
    const auto* w=reinterpret_cast<const uint4*>(wt)+l;
    const auto* a=reinterpret_cast<const unsigned*>(x+g*K)+e;
    const auto* a4=reinterpret_cast<const uint4*>(x)+e;
    float4 s=make_float4(0.f,0.f,0.f,0.f);
    #pragma unroll U
    for(int i=0;i<TILES;i++){
        int j=STEP?i*P+part:part*TILES+i;
        if constexpr(chunks!=P*TILES){if(j>=chunks)break;}
        constexpr int nt=GATE?(N/8):((N+15)/16);
        int kidx=(LAYOUT==2||LAYOUT==3)?i*P+part:j;
        int addr=(LAYOUT==4)?((j*nt+tile)*64):
                 ((LAYOUT==1||LAYOUT==3)?(tile*2*chunks+kidx)*32:(tile*chunks+kidx)*64);
        constexpr int stride=(LAYOUT==1||LAYOUT==3)?chunks*32:32;
        addr+=halfid*stride;
        uint4 p=reads8::vector<WA>(w+addr);
        if constexpr(XP){
            uint4 b=reads8::vector<XC>(a4+reads8::location<K,XA>(g,j)/8);
        stripe8::mma8(s,p.x,0,p.y,0,b.x,b.y);
        stripe8::mma8(s,p.z,0,p.w,0,b.z,b.w);
        }else{
        stripe8::mma8(s,p.x,0,p.y,0,a[16*j],a[16*j+4]);
        stripe8::mma8(s,p.z,0,p.w,0,a[16*j+8],a[16*j+12]);
        }
    }
    if constexpr(ROUND_PARTS){
        s.x=float(__float2bfloat16(s.x));s.y=float(__float2bfloat16(s.y));
    }
    __shared__ float2 partial[SINGLE?1:2][P][32];
    int g0=SINGLE?0:halfid;
    partial[g0][part][l]=make_float2(s.x,s.y);
    __syncthreads();
    if(part||(GATE&&halfid))return;
    #pragma unroll
    for(int i=1;i<P;i++){
        float2 v=partial[g0][i][l];
        s.x+=v.x;s.y+=v.y;
    }
    if constexpr(PREP){
        stripe8::mix_column(lo,e,s.x,s.y,kernel,A,bias,hist,control,y,mixed,decay,beta);
    }else if constexpr(GATE){
        float2 u=partial[1][0][l];
        #pragma unroll
        for(int i=1;i<P;i++){
            float2 v=partial[1][i][l];
            u.x+=v.x;u.y+=v.y;
        }
        #pragma unroll
        for(int i=0;i<2;i++){
            float a=i?s.y:s.x, b=i?u.y:u.x;
            if constexpr(ACT!=2){a=float(__float2bfloat16(a));b=float(__float2bfloat16(b));}
            float v=a/(1.f+expf(-a));
            if constexpr(ACT==0)v=float(__float2bfloat16(v));
            y[YP?reads8::write_index<N,YA>(2*e+i,lo):((2*e+i)*N+lo)]=__float2bfloat16(v*b);
        }
    }else if(N%16==0||lo<N){
        y[(2*e)*N+lo]=__float2bfloat16(s.x);
        y[(2*e+1)*N+lo]=__float2bfloat16(s.y);
        if constexpr(N==5120){
            if(mail && lo/640!=rank){
                dest=ship8::address(mail,rank,lo,2*e,self);
                ship8::send_pair(dest,lo,s.x,s.y);
            }
        }
    }
}
}
// Eight rows, contiguous or split-striped tensor-core reductions. BF16
// weights are transposed on groups of four pairs. Original shards remain.
#pragma once
namespace slices8 {
template<int K,int N,int P,int U,bool GATE,bool ROUND_PARTS,int TILES,int STEP,int GROUPS=1,bool STREAM=true,int PREP=0,int ACT=0,bool XP=false,bool YP=false,int LAYOUT=0,int XA=1,int WA=0,int XC=0,int YA=1>
__global__ void contract(const bf* __restrict__ x,const bf* __restrict__ wt,bf* __restrict__ y,
             const float* kernel=nullptr,const float* A=nullptr,const float* bias=nullptr,
             bf* hist=nullptr,const int* control=nullptr,bf* mixed=nullptr,float* decay=nullptr,float* beta=nullptr){
    static_assert(K%32==0);
    constexpr int chunks=K/32;
    int t=threadIdx.x,l=t%32,g=l/4,e=l%4;
    int group=t/(32*P),part=(t/32)%P;
    int tile=blockIdx.x*GROUPS+group;
    int lo=tile*(GATE?8:16)+g,hi=lo+(GATE?N:8);
    const auto* w=reinterpret_cast<const uint4*>(wt)+l;
    const auto* a=reinterpret_cast<const unsigned*>(x+g*K)+e;
    const auto* a4=reinterpret_cast<const uint4*>(x)+e;
    float4 s=make_float4(0.f,0.f,0.f,0.f);
    #pragma unroll U
    for(int i=0;i<TILES;i++){
        int j=STEP?i*P+part:part*TILES+i;
        if constexpr(chunks!=P*TILES){if(j>=chunks)break;}
        constexpr int nt=GATE?(N/8):((N+15)/16);
        int kidx=(LAYOUT==2||LAYOUT==3)?i*P+part:j;
        int addr=(LAYOUT==4)?((j*nt+tile)*64):
                 ((LAYOUT==1||LAYOUT==3)?(tile*2*chunks+kidx)*32:(tile*chunks+kidx)*64);
        constexpr int stride=(LAYOUT==1||LAYOUT==3)?chunks*32:32;
        uint4 p=reads8::vector<WA>(w+addr);
        uint4 q=reads8::vector<WA>(w+addr+stride);
        if constexpr(XP){
            uint4 b=reads8::vector<XC>(a4+reads8::location<K,XA>(g,j)/8);
        stripe8::mma8(s,p.x,q.x,p.y,q.y,b.x,b.y);
        stripe8::mma8(s,p.z,q.z,p.w,q.w,b.z,b.w);
        }else{
        stripe8::mma8(s,p.x,q.x,p.y,q.y,a[16*j],a[16*j+4]);
        stripe8::mma8(s,p.z,q.z,p.w,q.w,a[16*j+8],a[16*j+12]);
        }
    }
    if constexpr(ROUND_PARTS){
        // Match the original split-K output format before the FP32 sum.
        s.x=float(__float2bfloat16(s.x));s.y=float(__float2bfloat16(s.y));
        s.z=float(__float2bfloat16(s.z));s.w=float(__float2bfloat16(s.w));
    }
    __shared__ float4 split[GROUPS][P][32];
    if constexpr(P>1){
        split[group][part][l]=s;
        __syncthreads();
        if(part)return;
        #pragma unroll
        for(int i=1;i<P;i++){
            float4 v=split[group][i][l];
            s.x+=v.x;s.y+=v.y;s.z+=v.z;s.w+=v.w;
        }
    }
    if constexpr(PREP==1){
        stripe8::mix_column(lo,e,s.x,s.y,kernel,A,bias,hist,control,y,mixed,decay,beta);
        stripe8::mix_column(hi,e,s.z,s.w,kernel,A,bias,hist,control,y,mixed,decay,beta);
    }else if constexpr(GATE){
        #pragma unroll
        for(int i=0;i<2;i++){
            float a=i?s.y:s.x, b=i?s.w:s.z;
            if constexpr(ACT!=2){
                a=float(__float2bfloat16(a));b=float(__float2bfloat16(b));
            }
            float v=a/(1.f+expf(-a));
            if constexpr(ACT==0)v=float(__float2bfloat16(v));
            y[YP?reads8::write_index<N,YA>(2*e+i,lo):((2*e+i)*N+lo)]=__float2bfloat16(v*b);
        }
    }else{
        y[(2*e)*N+lo]=__float2bfloat16(s.x);
        y[(2*e+1)*N+lo]=__float2bfloat16(s.y);
        if(N%16==0||hi<N){
            y[(2*e)*N+hi]=__float2bfloat16(s.z);
            y[(2*e+1)*N+hi]=__float2bfloat16(s.w);
        }
    }
}
}

#include "paired.cuh"
#include "packpost.cuh"
#include "packdown.cuh"
#include "projection.cuh"
extern "C" int delta_layout8(const uint4* weight,unsigned* out,cudaStream_t st){
    constexpr int N=2064*5120/8;
    planes::arrange<54,0><<<(N+255)/256,256,0,st>>>(weight,out,N);
    return cudaGetLastError();
}
extern "C" int delta_proj8(bf* x,bf* w,bf* y,const float* kernel,const float* A,
          const float* bias,bf* hist,const int* control,bf* mixed,float* decay,float* beta,cudaStream_t st){
    delta_panels::project<54,0,8,4,1,1,0,2,3,1,0,1,1,0,1,0>
        <<<258,160,0,st>>>(x,reinterpret_cast<const unsigned*>(w),y,kernel,A,bias,hist,control,mixed,decay,beta);
    return cudaGetLastError();
}
extern "C" int post_layout8(const uint4* src,unsigned* dest,cudaStream_t st){
    constexpr int N=768*5120/8;
    planes::arrange<54,0><<<(N+255)/256,256,0,st>>>(src,dest,N);
    return cudaGetLastError();
}
extern "C" int post8(bf* x,bf* w,bf* y,void* boxes,int rank,void* self,cudaStream_t st){
    plane_post::merged<54,0,1,1,1,2,0,1,0,0,0,6,0,4,0,0>
        <<<160,128,0,st>>>(x,reinterpret_cast<const unsigned*>(w),y,boxes,rank,self);
    return cudaGetLastError();
}
#include "plane.cuh"
extern "C" int planew(const uint4* weight,unsigned* out,cudaStream_t st){
    planes::arrange<54,4><<<(planes::COUNT+255)/256,256,0,st>>>(weight,out,planes::COUNT);
    return cudaGetLastError();
}
extern "C" int gate8(bf* x,bf* w,bf* y,cudaStream_t st){
    planes::gate<54,4,4,1,8,2,0,4,1,0,1,1>
        <<<272,256,0,st>>>(x,reinterpret_cast<const unsigned*>(w),y);
    return cudaGetLastError();
}
extern "C" int down_layout8(const uint4* src,unsigned* dest,cudaStream_t st){
    constexpr int N=2176*5120/8;
    planes::arrange<54,4><<<(N+255)/256,256,0,st>>>(src,dest,N);
    return cudaGetLastError();
}
extern "C" int down8(bf* x,bf* w,bf* y,void* boxes,int rank,void* self,cudaStream_t st){
    plane_down::linear<54,4,4,1,1,0,0,1,0,1,3,1,0,5,0,1,4,0>
        <<<320,192,0,st>>>(x,reinterpret_cast<const unsigned*>(w),y,boxes,rank,self);
    return cudaGetLastError();
}

#include "peer.cuh"
#include "qsplit.cuh"
extern "C" int proj_rope8(bf* x,bf* w,bf* proj,float* qw,float* kw,bf* cos,bf* sin,
                          bf* q,bf* k,bf* v,int64_t* pos,unsigned* flags,cudaStream_t st){
    peer_rope::Work p{qw,kw,cos,sin,q,k,v,pos,flags};
    rotating_projection::qkv<9,1,1,1,1,1,2,1,0,0,1>
        <<<128,96,0,st>>>(x,reinterpret_cast<const uint4*>(w),proj);
    peer_rope::simple<4,0,0,0,0,0><<<8,128,0,st>>>(proj,p);
    return cudaGetLastError();
}

