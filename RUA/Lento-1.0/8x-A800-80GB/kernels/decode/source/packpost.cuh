// Keep the two original twelve-panel post fragments in one warp. Each
// fragment retains its FP32 accumulator until the final ordered addition.
#pragma once
#include "codec.cuh"
namespace plane_post {
template<int BASE,int L,int U,int LOAD,int KEYS,int SHAPE,int FALL,int OCC,int XLOAD,
         int SCHED,int EARLY,int GROUP,int ORDER,int WARPS,int SEND,int STEP>
__global__ __launch_bounds__(WARPS*32,OCC) void merged(const bf* __restrict__ x,
        const unsigned* __restrict__ w,bf* __restrict__ y,void* mail,int rank,void* self=nullptr){
    constexpr bool FULL=SHAPE<2;
    constexpr int K=768,N=5120,COUNT=K*N/8,CH=FULL?16:8,NT=N/CH,M=NT/8;
    constexpr int LOOPS=FULL?12:6;
    static_assert(NT%WARPS==0 && LOOPS%GROUP==0);
    int t=threadIdx.x,l=t&31,g=l/4,e=l&3;
    int tile=STEP?int(blockIdx.x)+int(t/32)*(NT/WARPS):int(blockIdx.x)*WARPS+t/32;
    if constexpr(ORDER==1)tile=(tile+M*(rank+1))%NT;
    if constexpr(ORDER==2)tile=(tile%8)*M+tile/8;
    if constexpr(ORDER==3)tile=((tile%8+rank+1)%8)*M+tile/8;
    int col=tile*CH+(FULL?2*g:g);
    bool peer=mail && tile/M!=rank;
    ship8::Packet packet;
    if constexpr(EARLY==2)if(peer)packet=ship8::address(mail,rank,col,2*e,self);
    auto f=[&](int j){
        return reads8::vector<XLOAD>(reinterpret_cast<const uint4*>(x)+e+reads8::location<K,1>(g,j)/8);
    };
    auto dot=[&](int j,float4& s){
        int p=((SHAPE&1)?tile*(LOOPS*2)+j:j*NT+tile)*64+l;
        uint4 a,b,x0,x1;
        constexpr int SIZE=FULL?1:2;
        if constexpr(SCHED==1){
            x0=f(j*SIZE);if constexpr(!FULL)x1=f(j*SIZE+1);
        }
        auto raw=planes::get<L,LOAD,KEYS>(w,p,COUNT);
        if constexpr(SCHED==0){
            x0=f(j*SIZE);if constexpr(!FULL)x1=f(j*SIZE+1);
        }
        planes::expand<BASE,FALL>(raw,w,p,COUNT,a,b);
        if constexpr(SCHED==2){
            x0=f(j*SIZE);if constexpr(!FULL)x1=f(j*SIZE+1);
        }
        if constexpr(FULL){
            stripe8::mma8(s,a.x,b.x,a.y,b.y,x0.x,x0.y);
            stripe8::mma8(s,a.z,b.z,a.w,b.w,x0.z,x0.w);
        }else{
            stripe8::mma8(s,a.x,0,a.y,0,x0.x,x0.y);
            stripe8::mma8(s,a.z,0,a.w,0,x0.z,x0.w);
            stripe8::mma8(s,b.x,0,b.y,0,x1.x,x1.y);
            stripe8::mma8(s,b.z,0,b.w,0,x1.z,x1.w);
        }
    };
    float4 left={},right={};
    #pragma unroll U
    for(int j=0;j<LOOPS;j+=GROUP){
        #pragma unroll
        for(int i=0;i<GROUP;i++)dot(j+i,left);
        #pragma unroll
        for(int i=0;i<GROUP;i++)dot(LOOPS+j+i,right);
    }
    if constexpr(EARLY==1)if(peer)packet=ship8::address(mail,rank,col,2*e,self);
    left.x+=right.x;left.y+=right.y;
    if constexpr(FULL){left.z+=right.z;left.w+=right.w;}
    auto a=__floats2bfloat162_rn(left.x,left.z);
    auto b=__floats2bfloat162_rn(left.y,left.w);
    auto ship=[&]{
        if(peer){
            if constexpr(!EARLY)packet=ship8::address(mail,rank,col,2*e,self);
            if constexpr(FULL)ship8::publish(packet,*reinterpret_cast<unsigned*>(&a),*reinterpret_cast<unsigned*>(&b));
            else ship8::send_pair(packet,col,left.x,left.y);
        }
    };
    if constexpr(SEND)ship();
    if constexpr(FULL){
        auto* ptr=reinterpret_cast<__nv_bfloat162*>(y)+e*N+col/2;
        ptr[0]=a;ptr[N/2]=b;
    }else{
        y[2*e*N+col]=__float2bfloat16(left.x);
        y[(2*e+1)*N+col]=__float2bfloat16(left.y);
    }
    if constexpr(!SEND)ship();
}
}
