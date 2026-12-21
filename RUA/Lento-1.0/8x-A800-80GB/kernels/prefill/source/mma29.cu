// Single warp per group of eight output channels. K tiles follow SM80 MMA order.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
using u=unsigned;
using B=__nv_bfloat16;
__device__ __forceinline__ void step(float(&acc)[4],u a,u b,u w,u z) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3},{%4,%4,%5,%5},{%6,%7},{%0,%1,%2,%3};"
                 :"+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3])
                 :"r"(a),"r"(b),"r"(w),"r"(z));
}
// m rows of activations. B operand is weight, packed K32 x channel8 by lane.
template<int M,int W,int R,bool STREAM>
__global__ void matrix(const u *__restrict__ x,const uint4 *__restrict__ wt,B* __restrict__ y,int n,int stripe) {
    constexpr int k=4096,mode=(M==1?1:0);
    constexpr int T=R/32;
    int warp=blockIdx.x*W+threadIdx.x/32;
    int lane=threadIdx.x%32;
    const u* src=x+((lane>>2)%M)*(k/2)+(lane&3);
    int lane_in_stripe=warp&(stripe-1);
    const uint4* w=wt+(warp-lane_in_stripe)*k+lane_in_stripe*32+lane;
    float acc[4]={},other[4]={};
    #pragma unroll 1
    for(int i=0;i<k;i+=R) {
        if(i==k/2 && mode!=0){
            #pragma unroll
            for(int idx=0;idx<4;idx++){
                other[idx]=acc[idx];acc[idx]=mode==4?float(B(acc[idx])):0.f;
            }
        }
        uint4 a[T];
        u b[T][4];
        #pragma unroll
        for(int t=0;t<T;t++){
            if constexpr(STREAM)a[t]=__ldcs(w+(i+t*32)*stripe);
            else a[t]=w[(i+t*32)*stripe];
        }
        #pragma unroll
        for(int t=0;t<T;t++){
            #pragma unroll
            for(int j=0;j<4;j++) b[t][j]=src[i/2+t*16+j*4];
        }
        #pragma unroll
        for(int t=0;t<T;t++){
            auto& slot=(mode==0 && t%2)?other:acc;
            step(slot,b[t][0],b[t][1],a[t].x,a[t].y);
            step(slot,b[t][2],b[t][3],a[t].z,a[t].w);
        }
    }
    if((lane>>2)<M){
        #pragma unroll
        for(int j=0;j<2;j++){
            if(mode==1||mode==3)other[j]=float(B(other[j]));
            if(mode==2||mode==3)acc[j]=float(B(acc[j]));
            if(mode!=4)acc[j]+=other[j];
        }
        // Two adjacent columns in each accumulator pair contain gate and up.
        B gate=B(acc[0]),up=B(acc[1]);
        float z=float(gate);
        B act=B(z/(1.f+expf(-z)));
        y[(lane>>2)*(n/2)+warp*4+(lane&3)]=__hmul_rn(act,up);
    }
}
template<int M>
int launch(const u*x,const uint4*w,B*y,int n,int k,int code,cudaStream_t s){
    #define CALL(I,W,R,S) case I:matrix<M,W,R,S><<<n/(8*W),W*32,0,s>>>(x,w,y,n,code/100);break
    switch(code%100){
        CALL(0,1,128,false);CALL(1,1,256,false);CALL(2,1,512,false);CALL(3,1,1024,false);
        CALL(4,2,128,false);CALL(5,2,256,false);CALL(6,2,512,false);CALL(7,2,1024,false);
        CALL(8,4,128,false);CALL(9,4,256,false);CALL(10,4,512,false);CALL(11,4,1024,false);
        CALL(12,1,256,true);CALL(13,1,512,true);CALL(14,2,256,true);CALL(15,2,512,true);
        CALL(16,4,256,true);CALL(17,4,512,true);
        default:return -1;
    }
    #undef CALL
    return cudaGetLastError();
}
extern "C" int mm29(const u*x,const uint4*w,B*y,int m,int n,int k,int code,cudaStream_t s) {
    if(n!=24576||k!=4096||m<=0||code<100)return -2;
    switch(m){
        case 1:return launch<1>(x,w,y,n,k,code,s);
        case 2:return launch<2>(x,w,y,n,k,code,s);
        case 8:return launch<8>(x,w,y,n,k,code,s);
        default:return -3;
    }
}
