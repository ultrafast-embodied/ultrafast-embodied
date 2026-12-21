// SM80 packed crops for the pinned single-view encoder.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
using B=__nv_bfloat16;
// 27 x 27 cells of 14 x 14 RGB per crop, in projection order.
// 0 is the overview, then the four stride-266 tiles of the 644-square view.
template<int N>
__global__ void pack(const float* __restrict__ overview,const float* __restrict__ full,B* __restrict__ out){
    int base=threadIdx.x+blockIdx.x*blockDim.x*N;
    #pragma unroll
    for(int j=0;j<N;j++){
        int i=base+blockDim.x*j;
        if(i>=5*729*588)continue;
        int view=i/(729*588),patch=i/588%729;
        int x=patch%27*14+i/3%14, y=patch/27*14+i/42%14, c=i%3;
        float v;
        if(view==0)v=overview[(c*378+y)*378+x];
        else {
            int crop=view-1;
            x+=266*(crop%2);y+=266*(crop/2);
            v=full[(c*644+y)*644+x];
        }
        v=fminf(255.f,fmaxf(0.f,rintf(v)));
        out[i]=B(__fdiv_rn(v-127.5f,127.5f));
    }
}
template<int T>
__global__ void planes(const unsigned char* __restrict__ rgb,float* __restrict__ dst) {
    int j=threadIdx.x+blockIdx.x*T;
    #pragma unroll
    for(int c=0;c<3;c++)dst[c*262144+j]=float(rgb[3*j+c]);
}
extern "C" int color20(const unsigned char*rgb,float*x,cudaStream_t st){
    planes<256><<<1024,256,0,st>>>(rgb,x);
    return cudaGetLastError();
}
extern "C" int crop20(const float*a,const float*b,B*y,int algo,cudaStream_t st){
    #define M(ID,T,N) case ID:pack<N><<<(5*729*588+T*N-1)/(T*N),T,0,st>>>(a,b,y);break
    switch(algo){
        M(0,128,1);M(1,256,1);M(2,256,2);M(3,128,4);
        default:return -1;
    }
    return cudaGetLastError();
}
template<int T>
__global__ void gather(const uint4* __restrict__ x,const uint4* __restrict__ y,
                       const long long* __restrict__ index,const bool* __restrict__ mask,uint4* __restrict__ out) {
    int b=blockIdx.x,t=threadIdx.x;
    int pos=index[b]*144;
    // Preserve the sign when multiplying a finite feature by a zero validity mask.
    bool on=mask[b];
    for(int i=t;i<288;i+=T){
        uint4 v=i<144?x[pos+i]:y[pos+i-144];
        if(!on){v.x&=0x80008000u;v.y&=0x80008000u;v.z&=0x80008000u;v.w&=0x80008000u;}
        out[b*288+i]=v;
    }
}
extern "C" int gather20(const uint4*x,const uint4*y,const long long*index,const bool*mask,uint4*out,int n,cudaStream_t st){
    gather<160><<<n,160,0,st>>>(x,y,index,mask,out);
    return cudaGetLastError();
}
