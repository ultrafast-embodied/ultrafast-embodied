// Eight K panels are common to all six warps. Warp five has no tail.
 // Optionally compute the mailbox there while the other five finish.
 // The six original FP32 terms are still added in ascending order.
// Each lane emits two complete BF16 pairs and sends them with no shuffle.
#pragma once
#include "codec.cuh"
namespace plane_down {
template<int BASE,int L,int U,int LOAD,int KEYS,int SHAPE,int FALL,int OCC,int XLOAD,int SCHED,int EARLY,int TAIL,int ORDER,int LEAD,int ROUTE,int KEEP,int LATE,int VAR>
__global__ __launch_bounds__(192,OCC) void linear(const bf* __restrict__ x,const unsigned* __restrict__ w,
         bf* __restrict__ y,void* mail,int rank,void* self=nullptr){
    constexpr int P=6,A=8,K=2176,SPLIT=0;
    static_assert(TAIL==1 && (LEAD==0 || LEAD==5));
    constexpr int N=5120, nt=N/16, chunks=K/32, loops=(chunks+P-1)/P;
    int t=threadIdx.x,l=t%32,g=l/4,e=l%4,part=t/32;
    if constexpr(VAR==1)part=part?part-1:5;
    if constexpr(VAR==2)part=5-part;
    bool chief=part==LEAD;
    int tile=blockIdx.x;
    if constexpr(ORDER==1)tile=(tile+40*(rank+1))%nt;
    if constexpr(ORDER==2)tile=tile%8*40+tile/8;
    if constexpr(ORDER==3)tile=((tile%8+rank+1)%8)*40+tile/8;
    int col=tile*16+2*g;
    bool peer=mail && tile/40!=rank;
    ship8::Packet packet;
    if constexpr(EARLY==2)if(peer && chief)packet=ship8::address(mail,rank,col,2*e,self);
    float4 sum={};
    const auto* act=reinterpret_cast<const uint4*>(x)+e;
    constexpr int COUNT=K*N/8;
    auto run=[&](int i){
        int j=SPLIT?i*P+part:part*loops+i;
        int addr=(SHAPE==0?j*nt+tile:tile*chunks+j)*64;
        uint4 a,b,f;
        if constexpr(SCHED==1)f=reads8::vector<XLOAD>(act+reads8::location<K,A>(g,j)/8);
        planes::Pair token=planes::get<L,LOAD,KEYS>(w,addr+l,COUNT);
        if constexpr(SCHED==0)f=reads8::vector<XLOAD>(act+reads8::location<K,A>(g,j)/8);
        planes::expand<BASE,FALL>(token,w,addr+l,COUNT,a,b);
        if constexpr(SCHED==2)f=reads8::vector<XLOAD>(act+reads8::location<K,A>(g,j)/8);
        stripe8::mma8(sum,a.x,b.x,a.y,b.y,f.x,f.y);
        stripe8::mma8(sum,a.z,b.z,a.w,b.w,f.z,f.w);
    };
    constexpr int END=!TAIL?loops:(SPLIT?chunks/P:((chunks-(P-1)*loops)>0?(chunks-(P-1)*loops):0));
    #pragma unroll U
    for(int i=0;i<END;i++){
        if constexpr(!TAIL && chunks!=loops*P){
            int j=SPLIT?i*P+part:part*loops+i;
            if(j>=chunks)break;
        }
        run(i);
    }
    if constexpr(EARLY==3)if(peer && chief)packet=ship8::address(mail,rank,col,2*e,self);
    if(part<5){
        #pragma unroll LATE
        for(int i=8;i<12;i++)run(i);
    }
    __shared__ float4 sums[P][32];
    if(!KEEP || !chief)sums[part][l]=sum;
    if constexpr(EARLY==1)if(peer && chief)packet=ship8::address(mail,rank,col,2*e,self);
    __syncthreads();
    if(!chief)return;
    float4 endpoint=sum;
    if constexpr(LEAD!=0)sum=sums[0][l];
    #pragma unroll
    for(int j=1;j<P;j++){
        float4 v=(j==LEAD)?endpoint:sums[j][l];
        sum.x+=v.x;sum.y+=v.y;sum.z+=v.z;sum.w+=v.w;
    }
    __nv_bfloat162 a=__floats2bfloat162_rn(sum.x,sum.z);
    __nv_bfloat162 b=__floats2bfloat162_rn(sum.y,sum.w);
    auto send=[&]{
        if(peer){
            if constexpr(!EARLY)packet=ship8::address(mail,rank,col,2*e,self);
            ship8::publish(packet,*reinterpret_cast<unsigned*>(&a),*reinterpret_cast<unsigned*>(&b));
        }
    };
    if constexpr(ROUTE)send();
    auto* out=reinterpret_cast<__nv_bfloat162*>(y)+e*N+col/2;
    out[0]=a;out[N/2]=b;
    if constexpr(!ROUTE)send();
}
}
