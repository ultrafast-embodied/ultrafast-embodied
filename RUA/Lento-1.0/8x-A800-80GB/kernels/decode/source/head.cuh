// A BF16 maximum is one ordered 32-bit key. A tie is resolved by the
// lowest local index, then by the lowest TP rank. The packed payload is
// delivered with its own generation; no other collective uses this bank.
#pragma once
namespace vocab8 {
constexpr unsigned ALL=0xffffffff;
constexpr int N=31040;
__device__ __forceinline__ unsigned key(bf v,unsigned idx) {
    unsigned a=__bfloat16_as_ushort(v);
    if((a&0x7fff)==0)a=0;
    unsigned o=(a&0x8000)?(a^0xffff):(a^0x8000);
    return (o<<16)|(0xffffu-idx);
}
struct alignas(128) Votes {
    unsigned seq;
    alignas(128) U64 data[2][8][8];
};
constexpr int OFFSET=4000*1024;
static_assert(OFFSET+sizeof(Votes)<=4*1024*1024);
__device__ __forceinline__ Votes* votes(Mail* m){
    return reinterpret_cast<Votes*>(reinterpret_cast<char*>(m)+OFFSET);
}
template<int GROUPS>
__global__ void join(const unsigned* top, Mail** boxes,int rank,int* state,int64_t* result){
    int t=threadIdx.x,r=t/32,l=t%32;
    __shared__ unsigned target, stop;
    Mail* base=boxes[rank];
    Votes* here=votes(base);
    if(t==0){
        stop=acquire(&base->abort);
        target=++here->seq;
    }
    unsigned val=0;
    #pragma unroll 4
    for(int i=l;i<GROUPS;i+=32)val=max(val,top[r*GROUPS+i]);
    unsigned local=__reduce_max_sync(ALL,val);
    __syncthreads();
    if(stop)return;
    unsigned tag=target,s=tag&1;
    if(l<8){
        U64 x=U64(tag)<<32|local;
        U64* dst=&votes(boxes[l])->data[s][rank][r];
        asm volatile("st.relaxed.sys.global.u64 [%0],%1;"::"l"(dst),"l"(x):"memory");
    }
    __syncthreads();
    unsigned payload=0;
    if(l<8){
        const U64* src=&here->data[s][l][r];
        U64 x, started=now();
        do {
            asm volatile("ld.relaxed.sys.global.u64 %0,[%1];":"=l"(x):"l"(src):"memory");
            if(unsigned(x>>32)==tag)break;
            if(now()-started>15000000000ULL || acquire(&base->abort)){
                release(&base->abort,1); atomicCAS(state+8,0,-410);break;
            }
        }while(true);
        payload=unsigned(x);
    }
    unsigned val16=payload>>16;
    unsigned best=__reduce_max_sync(ALL,val16);
    unsigned ranks=__ballot_sync(ALL,l<8 && val16==best);
    if(l==__ffs(ranks)-1)result[r]=l*N+0xffff-(payload&0xffffu);
}
}

// Direct row-major 8-token input. PACK=0 uses scalar lane loads,
// PACK=1 uses a common K permutation of BF16 operands, PACK=2 uses a
// warp register transpose to preserve the order of the original dot.
// The physical weight transpose is lossless in all cases.

namespace lm_project {
template<int Mode>
__device__ __forceinline__ uint4 read(const uint4* a){
    if constexpr(Mode==0)return *a;
    else if constexpr(Mode==1)return __ldcs(a);
    else if constexpr(Mode==2)return __ldcg(a);
    else{
        uint4 z;
        asm("ld.global.L1::evict_first.L2::128B.v4.u32 {%0,%1,%2,%3},[%4];":
            "=r"(z.x),"=r"(z.y),"=r"(z.z),"=r"(z.w):"l"(a));
        return z;
    }
}
__device__ __forceinline__ void swap(unsigned &x,unsigned &y,int bit,int lane){
    unsigned v=lane&bit?x:y;
    v=__shfl_xor_sync(0xffffffffU,v,bit,4);
    if(lane&bit)x=v;else y=v;
}
template<int PACK,int XC>
__device__ __forceinline__ uint4 load_row(const bf* x,int e){
    if constexpr(PACK==0){
        const unsigned* p=reinterpret_cast<const unsigned*>(x)+e;
        return make_uint4(p[0],p[4],p[8],p[12]);
    }else{
        uint4 r=read<XC>(reinterpret_cast<const uint4*>(x)+e);
        if constexpr(PACK==2){
            swap(r.x,r.y,1,e);swap(r.z,r.w,1,e);
            swap(r.x,r.z,2,e);swap(r.y,r.w,2,e);
        }
        return r;
    }
}
template<int K,int N,bool GATE,int P,int U,int PACK,int LAYOUT,int STEP,int WA,int XC,int HALF,int ACT=0,int EPILOGUE=0,int POST=0>
__global__ void proj(const bf* __restrict__ x,const uint4* __restrict__ wt,unsigned* __restrict__ top){
    constexpr int J=K/32,M=(J+P-1)/P;
    constexpr int NT=GATE?N/8:N/16;
    static_assert(N%16==0 && K%32==0 && !(GATE && HALF==2));
    int t=threadIdx.x,warp=t/32,l=t%32,e=l%4,g=l/4,part=warp%P;
    int halfid=HALF==0?0:HALF==2?(blockIdx.x%2):(warp/P);
    int tile=HALF==2?(blockIdx.x/2):blockIdx.x;
    int col=tile*(GATE?8:16)+g+halfid*(GATE?N:8);
    float4 y={};
    #pragma unroll U
    for(int i=0;i<M;i++){
        int j=STEP==1?i*P+part:part*M+i;
        if constexpr(M*P!=J)if(j>=J)break;
        int off=LAYOUT==0?(j*NT+tile)*64:LAYOUT==1?(tile*J+j)*64:
                LAYOUT==2?(j*NT+tile)*32:(tile*J*2+j)*32;
        constexpr int dist=LAYOUT==2?NT*J*32:LAYOUT==3?J*32:32;
        uint4 a=read<WA>(wt+off+l+dist*halfid);
        uint4 b={};
        if constexpr(!HALF)b=read<WA>(wt+off+l+dist);
        uint4 s=load_row<PACK,XC>(x+g*K+j*32,e);
        stripe8::mma8(y,a.x,b.x,a.y,b.y,s.x,s.y);
        stripe8::mma8(y,a.z,b.z,a.w,b.w,s.z,s.w);
    }
    constexpr int H=HALF==1?2:1;
    constexpr int D=HALF?2:4;
    __shared__ float sm[H][P][D][32];
    int h=HALF==1?halfid:0;
    if constexpr(P>1||GATE&&HALF){
        #pragma unroll
        for(int a=0;a<D;a++)sm[h][part][a][l]=reinterpret_cast<float*>(&y)[a];
        __syncthreads();
        if(part||(GATE&&halfid))return;
        #pragma unroll
        for(int j=1;j<P;j++){
            #pragma unroll
            for(int a=0;a<D;a++)reinterpret_cast<float*>(&y)[a]+=sm[h][j][a][l];
        }
        if constexpr(GATE&&HALF){
            y.z=sm[1][0][0][l];y.w=sm[1][0][1][l];
            #pragma unroll
            for(int j=1;j<P;j++){
                y.z+=sm[1][j][0][l];
                y.w+=sm[1][j][1][l];
            }
        }
    }
    static_assert(!GATE && !HALF && K==5120 && N==31040);
    // Round every dot product to BF16 before the local comparison.
    // A 16-column group keeps both rows assigned to each lane.
    unsigned a=max(vocab8::key(__float2bfloat16(y.x),col),vocab8::key(__float2bfloat16(y.z),col+8));
    unsigned b=max(vocab8::key(__float2bfloat16(y.y),col),vocab8::key(__float2bfloat16(y.w),col+8));
    #pragma unroll
    for(int i=16;i>=4;i/=2){
        a=max(a,__shfl_xor_sync(0xffffffff,a,i));
        b=max(b,__shfl_xor_sync(0xffffffff,b,i));
    }
    if(g==0){
        top[(2*e)*(N/16)+tile]=a;
        top[(2*e+1)*(N/16)+tile]=b;
    }
}
}

#include "vplane.cuh"
extern "C" int planehead(const uint4* wt,unsigned* out,cudaStream_t st){
    constexpr int N=31040*5120/8;
    planes::arrange<54,4><<<(N+255)/256,256,0,st>>>(wt,out,N);
    return cudaGetLastError();
}
extern "C" int head8(const bf* x,const uint4* w,Mail** boxes,int rank,int* state,
                     unsigned* partial,int64_t* out,cudaStream_t st){
    native_head::coded<54,4,4,1,1,1,0,1,0,0>
        <<<1940,256,0,st>>>(x,reinterpret_cast<const unsigned*>(w),partial);
    vocab8::join<1940><<<1,256,0,st>>>(partial,boxes,rank,state,out);
    return cudaGetLastError();
}
