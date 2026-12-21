#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <type_traits>
using b=__nv_bfloat16;
using b2=__nv_bfloat162;
template<int N,int T,int STREAM,int UNROLL>
__global__ void __launch_bounds__(T) glu(const b* gate,const b* up,b* output,int stride){
    using Type=typename std::conditional<N==8,uint4,uint2>::type;
    int col=blockIdx.x*(T*UNROLL)+threadIdx.x;
    int row=blockIdx.y;
    Type g[UNROLL],u[UNROLL],z[UNROLL];
    auto p=reinterpret_cast<const Type*>(gate+row*stride);
    auto q=reinterpret_cast<const Type*>(up+row*stride);
    #pragma unroll
    for(int j=0;j<UNROLL;j++){
        int ix=col+j*T;
        if constexpr(STREAM&1){g[j]=__ldcs(p+ix);u[j]=__ldcs(q+ix);}
        else{g[j]=p[ix];u[j]=q[ix];}
    }
    #pragma unroll
    for(int j=0;j<UNROLL;j++){
        #pragma unroll
        for(int i=0;i<N;i++){
            float x=float(reinterpret_cast<b*>(g+j)[i]);
            reinterpret_cast<b*>(z+j)[i]=b(x/(1.f+expf(-x)));
        }
        #pragma unroll
        for(int i=0;i<N/2;i++)
            reinterpret_cast<b2*>(z+j)[i]=__hmul2_rn(reinterpret_cast<b2*>(z+j)[i],reinterpret_cast<b2*>(u+j)[i]);
    }
    auto r=reinterpret_cast<Type*>(output+row*12288);
    #pragma unroll
    for(int j=0;j<UNROLL;j++){
        int ix=col+j*T;
        if constexpr(STREAM&2)__stcs(r+ix,z[j]);else r[ix]=z[j];
    }
}
extern "C" int glu24(const b*g,const b*u,b*y,int n,int stride,int algo,cudaStream_t st){
    #define CALL(I,L,T,S,R) case I:glu<L,T,S,R><<<dim3(12288/L/T/R,n),T,0,st>>>(g,u,y,stride);break
    #define SET(I,L,T,R) CALL(I,L,T,0,R);CALL(I+1,L,T,1,R);CALL(I+2,L,T,2,R);CALL(I+3,L,T,3,R)
    switch(algo){
        SET(1,8,128,1); SET(5,8,256,1); SET(9,8,512,1);
        SET(13,4,128,2); SET(17,4,256,2); SET(21,4,512,2);
        SET(25,8,128,2); SET(29,8,256,2); SET(33,8,64,2);
        default:return -1;
    }
    return cudaGetLastError();
}
