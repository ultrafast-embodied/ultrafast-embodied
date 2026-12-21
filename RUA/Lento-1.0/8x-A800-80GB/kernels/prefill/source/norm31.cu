// SM80 BF16 residual and norm. Each subgroup preserves the ordered tree
// specified by finish_norm<4096,T,512>, including the BF16 double rounding.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
using b=__nv_bfloat16;
using v=__nv_bfloat162;
template<int T,int C,int GROUP>
__global__ void __launch_bounds__(C) ordered(const v* x,const v* skip,const v* scale,v* residual,v* y) {
    constexpr int N=2048/C;
    int t=threadIdx.x,base=2048*blockIdx.x;
    __shared__ v tile[2048];
    __shared__ float stage[4*T];
    v reg[N];
    #pragma unroll
    for(int i=0;i<N;i++) {
        int j=t+i*C;
        v val=x[base+j];
        if(skip){
            val=__hadd2_rn(val,skip[base+j]);
            residual[base+j]=val;
        }
        reg[i]=tile[j]=val;
    }
    __syncthreads();
    float acc=0;
    if(t<4*T/GROUP){
        float sum[GROUP]={};
        #pragma unroll
        for(int i=0;i<1024/T;i++){
            #pragma unroll
            for(int j=0;j<GROUP;j++){
                float a=float(reinterpret_cast<b*>(tile)[i*4*T+t*GROUP+j]);
                sum[j]+=__fmul_rn(a,a);
            }
        }
        if constexpr(GROUP==4)acc=((sum[0]+sum[1])+sum[2])+sum[3];
        else{
            #pragma unroll
            for(int j=0;j<GROUP;j++)stage[t*GROUP+j]=sum[j];
        }
    }
    if constexpr(GROUP<4){
        __syncthreads();
        if(t<T)acc=((stage[t*4]+stage[t*4+1])+stage[t*4+2])+stage[t*4+3];
    }
    if constexpr(T==64){
        __syncthreads();
        if(t>=32&&t<64)stage[t]=acc;
        __syncthreads();
        if(t<32)acc+=stage[t+32];
    }
    if(t<32){
        #pragma unroll
        for(int h=16;h>0;h/=2)acc+=__shfl_down_sync(0xffffffff,acc,h);
        if(t==0)stage[0]=rsqrtf(__fmul_rn(acc,1.f/4096)+1.e-6f);
    }
    __syncthreads();
    float inv=stage[0];
    #pragma unroll
    for(int i=0;i<N;i++){
        int j=t+i*C;
        auto a=__bfloat1622float2(reg[i]);
        auto z=__floats2bfloat162_rn(a.x*inv,a.y*inv);
        y[base+(j&~15)+((j&3)<<2)+((j>>2)&3)]=__hmul2_rn(z,scale[j]);
    }
}
extern "C" int norm31(const v*x,const v*s,const v*w,v*z,v*y,int n,int algo,cudaStream_t st){
    #define LAUNCH(T,C,L) ordered<T,C,L><<<n,C,0,st>>>(x,s,w,z,y)
    #define TRY(I,C,L) case I:if(n>=16){LAUNCH(32,C,L);}else if(n==8){LAUNCH(64,C,L);}else return -1;break
    switch(algo){
        TRY(1,256,1);TRY(2,256,2);TRY(3,256,4);TRY(4,512,1);TRY(5,512,2);TRY(6,512,4);
        TRY(7,1024,1);TRY(8,1024,2);TRY(9,1024,4);
        default:return -2;
    }
    return cudaGetLastError();
}
