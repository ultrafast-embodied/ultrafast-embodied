// Pair adjacent output channels between the two 8-row MMA fragments.
// Each lane emits two complete BF16 pairs and sends them with no shuffle.
#pragma once
namespace paired {
template<int K,int P,int A,int U,int LOAD,int EARLY,int ORDER,int SHAPE,int STAGE,
         int TAIL,int ROUTE,int XLOAD,int SPLIT=0,int OCC=1>
__global__ __launch_bounds__(P*32,OCC) void linear(const bf* __restrict__ x,const bf* __restrict__ w,
         bf* __restrict__ y,void* mail,int rank,void* self=nullptr){
    constexpr int N=5120, nt=N/16, chunks=K/32, loops=(chunks+P-1)/P;
    int t=threadIdx.x,l=t%32,g=l/4,e=l%4,part=t/32;
    int tile=blockIdx.x;
    if constexpr(ORDER==1)tile=(tile+40*(rank+1))%nt;
    if constexpr(ORDER==2)tile=tile%8*40+tile/8;
    if constexpr(ORDER==3)tile=((tile%8+rank+1)%8)*40+tile/8;
    int col=tile*16+2*g;
    bool peer=mail && tile/40!=rank;
    ship8::Packet packet;
    if constexpr(EARLY==2)if(peer && !part)packet=ship8::address(mail,rank,col,2*e,self);
    float4 sum={};
    const auto* act=reinterpret_cast<const uint4*>(x)+e;
    const auto* weight=reinterpret_cast<const uint4*>(w)+l;
    auto run=[&](int i){
        int j=SPLIT?i*P+part:part*loops+i;
        int addr=(SHAPE==0?j*nt+tile:tile*chunks+j)*64;
        uint4 a=reads8::vector<LOAD>(weight+addr);
        uint4 b=reads8::vector<LOAD>(weight+addr+32);
        uint4 f=reads8::vector<XLOAD>(act+reads8::location<K,A>(g,j)/8);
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
    if constexpr(TAIL && END<loops){
        #pragma unroll
        for(int i=END;i<loops;i++){
            int j=SPLIT?i*P+part:part*loops+i;
            if(j<chunks)run(i);
        }
    }
    __shared__ float4 sums[P][32];
    if constexpr(STAGE==0)sums[part][l]=sum;
    else if(part)sums[part][l]=sum;
    if constexpr(EARLY==1)if(peer && !part)packet=ship8::address(mail,rank,col,2*e,self);
    __syncthreads();
    if(part)return;
    #pragma unroll
    for(int j=1;j<P;j++){
        float4 v=sums[j][l];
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
