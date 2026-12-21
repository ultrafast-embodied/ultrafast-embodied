// Load contiguous activation rows without launching a transpose kernel.
// Each warp stages a private [8,32] BF16 tile, xor-swizzled in 16-byte
// groups so ldmatrix can read four 8x8 matrices in their original order.
#pragma once
namespace panels {
template<int W>
__device__ __forceinline__ uint4 weights(const uint4* p){
    if constexpr(W==0)return *p;
    if constexpr(W==1)return __ldcs(p);
    if constexpr(W==2)return __ldcg(p);
    uint4 v;
    if constexpr(W==4)
        asm("ld.global.L1::evict_first.L2::256B.v4.u32 {%0,%1,%2,%3},[%4];":
          "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p));
    else if constexpr(W==5)
        asm("ld.global.L2::128B.v4.u32 {%0,%1,%2,%3},[%4];":
          "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p));
    else asm("ld.global.L1::evict_first.L2::128B.v4.u32 {%0,%1,%2,%3},[%4];":
        "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p));
    return v;
}
template<int K,int P,int B,int STEP,bool CACHE>
__device__ __forceinline__ void stage(const bf* x,uint4* buf,int i,int split,int lane){
    constexpr int J=K/32,M=(J+P-1)/P;
    int r=lane/4,c=lane%4;
    #pragma unroll
    for(int t=0;t<B;t++){
        int j=STEP?(i+t)*P+split:split*M+i+t;
        bool valid=(i+t<M && j<J);
        auto src=x+(valid?(r*K+j*32+c*8):0);
        auto slot=buf+t*32+r*4+((r%4)^c);
        unsigned addr=static_cast<unsigned>(__cvta_generic_to_shared(slot));
        if constexpr(CACHE)
            asm volatile("cp.async.ca.shared.global [%0],[%1],16,%2;"::"r"(addr),"l"(src),"r"(valid?16:0):"memory");
        else
            asm volatile("cp.async.cg.shared.global [%0],[%1],16,%2;"::"r"(addr),"l"(src),"r"(valid?16:0):"memory");
    }
    asm volatile("cp.async.commit_group;":::"memory");
}
__device__ __forceinline__ uint4 ordered(const uint4* buf,int lane){
    int r=lane%8,c=lane/8;
    auto slot=buf+r*4+((r%4)^c);
    unsigned addr=static_cast<unsigned>(__cvta_generic_to_shared(slot));
    uint4 a;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":
                 "=r"(a.x),"=r"(a.y),"=r"(a.z),"=r"(a.w):"r"(addr):"memory");
    return a;
}
template<int K,int N,bool GATE,int P,int B,int U,int STEP,int HALF,int WA,bool CACHE,
         bool ROUND,bool DOUBLE,int LAYOUT=0,int ACT=0,int POST=0,bool PREP=false,bool PAD=false,bool PRIVATE=false,bool FULL=false,int DISTRIBUTE=0,bool FUSE=false>
__global__ void run(const bf* __restrict__ x,const uint4* __restrict__ wt,bf* __restrict__ out,
                 const float* kernel=nullptr,const float* A=nullptr,const float* bias=nullptr,
                 bf* hist=nullptr,const int* control=nullptr,bf* mixed=nullptr,float* decay=nullptr,float* beta=nullptr){
    constexpr int M=(K/32+P-1)/P,J=PAD?P*M:K/32,nt=GATE?N/8:(N+15)/16;
    constexpr int W=HALF==1?P*2:P,slots=DOUBLE?2:1;
    constexpr int stride=32*B;
    static_assert(W*slots*B*512<=49152 && (!GATE||HALF!=2));
    __shared__ uint4 sm[W][slots*stride];
    int t=threadIdx.x,warp=t/32,lane=t%32,e=lane%4,g=lane/4;
    int split=warp%P,half=HALF==0?0:(HALF==1?warp/P:blockIdx.x%2);
    int tile=HALF==2?blockIdx.x/2:blockIdx.x;
    // A bijection of tile IDs can distribute a group of workers over
    // different memory partitions. Preserve ownership of both halves.
    constexpr int ways=DISTRIBUTE==0?1:DISTRIBUTE;
    static_assert(nt%ways==0);
    if constexpr(ways>1)tile=(tile%ways)*(nt/ways)+tile/ways;
    int col=tile*(GATE?8:16)+g+half*(GATE?N:8);
    float4 y={};
    auto* base=sm[warp];
    if constexpr(DOUBLE)stage<K,P,B,STEP,CACHE>(x,base,0,split,lane);
    constexpr int loop=FULL?((M+B-1)/B):U;
    #pragma unroll loop
    for(int i=0;i<M;i+=B){
        int active=DOUBLE?(i/B)%2:0;
        if constexpr(DOUBLE)stage<K,P,B,STEP,CACHE>(x,base+stride*(1-active),i+B,split,lane);
        else stage<K,P,B,STEP,CACHE>(x,base,i,split,lane);
        uint4 a[B],b[B];
        #pragma unroll
        for(int z=0;z<B;z++){
            int j=STEP?(i+z)*P+split:split*M+i+z;
            bool valid=(i+z<M && j<J);
            int ix=(LAYOUT&1)?(tile*J+j):(j*nt+tile);
            int p=LAYOUT<2?(ix*64+half*32+lane):(LAYOUT==2?((half*J+j)*nt+tile)*32+lane:
                  ((tile*2+half)*J+j)*32+lane);
            constexpr int distance=LAYOUT<2?32:LAYOUT==2?nt*J*32:J*32;
            a[z]=valid?weights<WA>(wt+p):make_uint4(0,0,0,0);
            if constexpr(HALF==0)b[z]=valid?weights<WA>(wt+p+distance):make_uint4(0,0,0,0);
            else b[z]={};
        }
        if constexpr(DOUBLE)asm volatile("cp.async.wait_group 1;":::"memory");
        else asm volatile("cp.async.wait_group 0;":::"memory");
        __syncwarp();
        #pragma unroll
        for(int z=0;z<B;z++){
            uint4 v=ordered(base+stride*active+z*32,lane);
            stripe8::mma8(y,a[z].x,b[z].x,a[z].y,b[z].y,v.x,v.y);
            stripe8::mma8(y,a[z].z,b[z].z,a[z].w,b[z].w,v.z,v.w);
        }
        __syncwarp();
    }
    if constexpr(DOUBLE)asm volatile("cp.async.wait_group 0;":::"memory");
    if constexpr(ROUND){
        y.x=float(__float2bfloat16(y.x));y.y=float(__float2bfloat16(y.y));
        if constexpr(!HALF){y.z=float(__float2bfloat16(y.z));y.w=float(__float2bfloat16(y.w));}
    }
    __shared__ float4 reserved[PRIVATE?W*32:1];
    if constexpr(!PRIVATE)__syncthreads();
    auto* totals=PRIVATE?reserved:reinterpret_cast<float4*>(sm);
    totals[warp*32+lane]=y;
    __syncthreads();
    if(split||(GATE&&half))return;
    #pragma unroll
    for(int j=1;j<P;j++){
        float4 v=totals[(warp+j)*32+lane];
        y.x+=v.x;y.y+=v.y;
        if constexpr(!HALF){y.z+=v.z;y.w+=v.w;}
    }
    if constexpr(HALF&&GATE){
        auto v=totals[P*32+lane];
        y.z=v.x;y.w=v.y;
        #pragma unroll
        for(int j=1;j<P;j++){
            float4 z=totals[(P+j)*32+lane];
            y.z+=z.x;y.w+=z.y;
        }
    }
    if constexpr(PREP){
        stripe8::mix_column<FUSE>(col,e,y.x,y.y,kernel,A,bias,hist,control,out,mixed,decay,beta);
        if constexpr(!HALF)stripe8::mix_column<FUSE>(col+8,e,y.z,y.w,kernel,A,bias,hist,control,out,mixed,decay,beta);
    }else if constexpr(GATE){
        #pragma unroll
        for(int j=0;j<2;j++){
            int r=e*2+j;
            float a=j?y.y:y.x,b=j?y.w:y.z;
            if constexpr(ACT!=2){a=float(__float2bfloat16(a));b=float(__float2bfloat16(b));}
            float m=a/(1.f+expf(-a));
            if constexpr(ACT==0)m=float(__float2bfloat16(m));
            int dst=r*N+col;
            if constexpr(POST>0)dst=((r/POST*(N/32)+col/32)*POST+r%POST)*32+packed_x8::index(col%32);
            out[dst]=__float2bfloat16(m*b);
        }
    }else{
        if(N%16==0 || col<N){
            out[(e*2)*N+col]=__float2bfloat16(y.x);
            out[(e*2+1)*N+col]=__float2bfloat16(y.y);
        }
        if constexpr(!HALF)if(N%16==0 || col+8<N){
            out[(e*2)*N+col+8]=__float2bfloat16(y.z);
            out[(e*2+1)*N+col+8]=__float2bfloat16(y.w);
        }
    }
}
}
