#pragma once
#include "codec.cuh"
namespace native_head {
template<int BASE,int L,int U,int W,int ORDER,int FALL,int SHAPE,int OCC,int XC,int SCHED>
__global__ __launch_bounds__(256,OCC) void coded(const bf* __restrict__ x,const unsigned* __restrict__ wt,unsigned* __restrict__ top){
    constexpr int K=5120,N=31040,JVAL=K*N/8,P=8,GATE=0,HALF=0,STEP=0;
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
        int off=(SHAPE?j*NT+tile:tile*J+j)*64+l;
        uint4 a,b,s;
        if constexpr(SCHED==1)s=lm_project::load_row<1,XC>(x+g*K+j*32,e);
        planes::Pair p=planes::get<L,W,ORDER>(wt,off,JVAL);
        if constexpr(SCHED==0)s=lm_project::load_row<1,XC>(x+g*K+j*32,e);
        planes::expand<BASE,FALL>(p,wt,off,JVAL,a,b);
        if constexpr(SCHED==2)s=lm_project::load_row<1,XC>(x+g*K+j*32,e);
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
