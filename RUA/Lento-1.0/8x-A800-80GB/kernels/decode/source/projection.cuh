// Reversible BF16 layout for DeltaNet projection. Vertically pair the
// consecutive 32-term groups of each 1024-term split. Keep arithmetic and
// the entire state update identical to the five-way reference.
#pragma once
#include "codec.cuh"
namespace direct_pairs {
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
    if constexpr(MAP==4){
        // (0,1), (4,5), (2,3), (6,7) across four lanes. One
        // exchange per uint2 is enough to read the original dot order.
        int t=(e&1)*2+(e>>1);
        const auto* q=reinterpret_cast<const uint2*>(p)+t;
        uint2 a,b;
        if constexpr(LOAD==1){a=__ldcs(q);b=__ldcs(q+4);}
        else if constexpr(LOAD==2){a=__ldcg(q);b=__ldcg(q+4);}
        else{a=q[0];b=q[4];}
        turn(a.x,a.y,1,e);turn(b.x,b.y,1,e);
        return make_uint4(a.x,a.y,b.x,b.y);
    }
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
namespace delta_panels {
template<int ORDER>
__device__ __forceinline__ int panel(int job){
    if constexpr(!ORDER)return job;
    if constexpr(ORDER==1)return job<2?job+256:job-2;
    if constexpr(ORDER==2)return 257-job;
    if constexpr(ORDER==3)return job<160?job:(job<162?job+96:job-2);
    if constexpr(ORDER==4)return job<160?job:(job%2?((job-160)/2+209):((job-160)/2+160));
    if constexpr(ORDER==5)return (job%2)*129+job/2;
    if(job<2)return job+256;
    job-=2;
    if constexpr(ORDER==6)return job>=192?job-96:(job%2?job/2+160:job/2);
    if constexpr(ORDER==7)return job%2*128+job/2;
    if constexpr(ORDER==8)return job%4*64+job/4;
    if constexpr(ORDER==9)return job%8*32+job/8;
    if constexpr(ORDER==10)return job%16*16+job/16;
    return ((job+128)&255);
}
// The warp reducing the five FP32 parts also owns the complete
// eight-row time axis of its eight causal columns. It can read the
// committed history before the final MMA. This CTA is the only writer.
template<int PHASE,int MAP,int WT,int LOAD>
struct Tail {
    int col,e;
    float4 tap;
    float single;
    unsigned state;
    unsigned three[3];
    __device__ __forceinline__ void fetch(int tile,int lane,const float* kernel,const int* control,const bf* hist){
        int first=tile*8;
        col=first+(MAP?lane%8:lane/4);
        e=MAP?lane/8:lane%4;
        auto* src=hist+control[26]*3840;
        if constexpr(WT==0)tap=reinterpret_cast<const float4*>(kernel)[col];
        else single=kernel[4*first+lane];
        if constexpr(LOAD==0){
            #pragma unroll
            for(int j=0;j<3;j++)three[j]=__bfloat16_as_ushort(src[1280*j+col]);
        }else{
            int phase=lane/8;
            int channel=first+lane%8;
            state=phase<3?__bfloat16_as_ushort(src[phase*1280+channel]):0;
        }
    }
    __device__ __forceinline__ void finish(int l,float2 result,bf* hist,bf* mixed){
        if constexpr(WT){
            #pragma unroll
            for(int j=0;j<4;j++)reinterpret_cast<float*>(&tap)[j]=__shfl_sync(0xffffffff,single,4*(col%8)+j);
        }
        if constexpr(LOAD){
            #pragma unroll
            for(int j=0;j<3;j++)three[j]=__shfl_sync(0xffffffff,state,j*8+col%8);
        }
        __nv_bfloat162 z=__floats2bfloat162_rn(result.x,result.y);
        unsigned data=*reinterpret_cast<unsigned*>(&z);
        if constexpr(MAP)data=__shfl_sync(0xffffffff,data,4*(l%8)+l/8);
        unsigned prev=__shfl_up_sync(0xffffffff,data,MAP?8:1,MAP?32:4);
        unsigned old=__shfl_up_sync(0xffffffff,data,MAP?16:2,MAP?32:4);
        bf lag0=__ushort_as_bfloat16(static_cast<unsigned short>(e>=2?old>>16:(e?three[2]:three[0])));
        bf lag1=__ushort_as_bfloat16(static_cast<unsigned short>(e?prev:three[1]));
        bf lag2=__ushort_as_bfloat16(static_cast<unsigned short>(e?prev>>16:three[2]));
        // All readers of the committed slot have retired in this warp.
        __syncwarp();
        #pragma unroll
        for(int j=0;j<2;j++){
            int t=2*e+j;
            bf v=__ushort_as_bfloat16(static_cast<unsigned short>(data>>(16*j)));
            float y=float(__float2bfloat16(float(lag0)*tap.x))+float(__float2bfloat16(float(lag1)*tap.y));
            y+=float(__float2bfloat16(float(lag2)*tap.z));
            y+=float(__float2bfloat16(float(v)*tap.w));
            mixed[t*1280+col]=__float2bfloat16(y/(1.f+expf(-y)));
            bf* target=hist+(t+1)*3840+col;
            target[0]=lag1;target[1280]=lag2;target[2560]=v;
            lag0=lag1;lag1=lag2;lag2=v;
        }
    }
};
template<int BASE,int L,int B,int U,int ORDER,int WA,int CACHE,int MAP,int TAIL,int XTIME,int PRE,int OCC,int KEYS,int FALL,int DELAY,int ROW>
__global__ __launch_bounds__(160,OCC) void project(const bf* __restrict__ x,const unsigned* __restrict__ w,bf* __restrict__ gates,
                 const float* kernel,const float* A,const float* bias,bf* hist,const int* control,
                 bf* mixed,float* decay,float* beta){
    constexpr int K=5120,P=5,M=32;
    int t=threadIdx.x,z=t/32,l=t%32;
    int ix=panel<ORDER>(blockIdx.x),col=ix*8+l/4;
    constexpr int n=5120*2064/8;
    static_assert(B>0 && B<=8 && M%B==0 && B%2==0 && MAP>0);
    auto where=[&](int j){
        int p=(z*M+j)/2;
        return (ROW?(ix*80+p):(p*258+ix))*64+l;
    };
    auto activation=[&](int j){
        return direct_pairs::fragment<CACHE,MAP>(x+(l/4)*K+(z*32+j)*32,l%4);
    };
    if constexpr(PRE)if(!z && col<1280){
        if constexpr(PRE&1)asm volatile("prefetch.global.L1 [%0];"::"l"(kernel+col*4));
        if constexpr(PRE&2)if((l&3)<3){
            const bf* p=hist+control[26]*3840+1280*(l&3)+col;
            asm volatile("prefetch.global.L1 [%0];"::"l"(p));
        }
    }
    static_assert(PRE==0);
    Tail<3,1,1,1> window;
    auto history=[&](){
        // Only the 160 convolution tiles read their pre-existing three taps.
        if(!z && ix<160)window.fetch(ix,l,kernel,control,hist);
    };
    float4 a={};
    #pragma unroll U
    for(int i=0;i<M;i+=B){
        planes::Pair token[B/2];
        uint4 inputs[B],mat[B];
        if constexpr(XTIME==0){
            #pragma unroll
            for(int j=0;j<B;j++)inputs[j]=activation(i+j);
        }
        #pragma unroll
        for(int j=0;j<B;j+=2){
            token[j/2]=planes::get<L,WA,KEYS>(w,where(i+j),n);
            if constexpr(XTIME==1){inputs[j]=activation(i+j);inputs[j+1]=activation(i+j+1);}
            if constexpr(DELAY==0)planes::expand<BASE,FALL>(token[j/2],w,where(i+j),n,mat[j],mat[j+1]);
        }
        if constexpr(XTIME==2){
            #pragma unroll
            for(int j=0;j<B;j++)inputs[j]=activation(i+j);
        }
        #pragma unroll
        for(int j=0;j<B;j++){
            if constexpr(XTIME==3)inputs[j]=activation(i+j);
            if constexpr(DELAY==1)if(!(j&1))planes::expand<BASE,FALL>(token[j/2],w,where(i+j),n,mat[j],mat[j+1]);
            uint4 v=inputs[j];
            stripe8::mma8(a,mat[j].x,0,mat[j].y,0,v.x,v.y);
            stripe8::mma8(a,mat[j].z,0,mat[j].w,0,v.z,v.w);
        }
    }
    history();
    __shared__ float2 parts[160];
    float2 result=make_float2(a.x,a.y);
    if(z)parts[t]=result;
    __syncthreads();
    if(z)return;
    #pragma unroll
    for(int j=1;j<P;j++){
        float2 v=parts[j*32+l];
        result.x+=v.x;result.y+=v.y;
    }
    if(ix<160)window.finish(l,result,hist,mixed);
    else stripe8::mix_column<true>(col,l%4,result.x,result.y,kernel,A,bias,hist,control,gates,mixed,decay,beta);
}
}
