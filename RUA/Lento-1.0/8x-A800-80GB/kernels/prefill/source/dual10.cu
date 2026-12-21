// SM80 Molmo kernels for a shared BF16 residual, QKV and MLP path.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <type_traits>
namespace m10 {
using b=__nv_bfloat16;
using b2=__nv_bfloat162;
using U=unsigned;
struct __align__(8) P {b2 x,y;};
__device__ __forceinline__ P add(P a,P b) {return {__hadd2_rn(a.x,b.x),__hadd2_rn(a.y,b.y)};}
__device__ __forceinline__ P mul(P a,P b) {return {__hmul2_rn(a.x,b.x),__hmul2_rn(a.y,b.y)};}
__device__ __forceinline__ P rescale(P a,float f,P w) {
    auto x=__bfloat1622float2(a.x),y=__bfloat1622float2(a.y);
    P z={__floats2bfloat162_rn(x.x*f,x.y*f),__floats2bfloat162_rn(y.x*f,y.y*f)};
    return mul(z,w);
}
__device__ __forceinline__ void sq(float(&s)[4],P a) {
    auto x=__bfloat1622float2(a.x),y=__bfloat1622float2(a.y);
    s[0]+=__fmul_rn(x.x,x.x);s[1]+=__fmul_rn(x.y,x.y);
    s[2]+=__fmul_rn(y.x,y.x);s[3]+=__fmul_rn(y.y,y.y);
}
__device__ __forceinline__ float scalar(float(&s)[4]) {return ((s[0]+s[1])+s[2])+s[3];}
template<int D>
__device__ __forceinline__ float inv(float v) {
    #pragma unroll
    for(int k=16;k;k>>=1)v+=__shfl_down_sync(0xffffffff,v,k);
    return rsqrtf(__fmul_rn(__shfl_sync(0xffffffff,v,0),1.f/D)+1.e-6f);
}
// Match T exactly. Retain all BF16 intermediates in registers. T is the
// original vector reduction width, including the single-warp prefill case.
template<int T>
__global__ void norm(const P* input,const P* skip,const P* w,P* out,P* norm) {
    constexpr int N=1024/T;
    int t=threadIdx.x,base=blockIdx.x*1024+t;
    P reg[N]; float acc[4]={};
    #pragma unroll
    for(int i=0;i<N;i++){
        int j=base+i*T;
        reg[i]=skip?add(input[j],skip[j]):input[j];
        sq(acc,reg[i]);
        if(skip)out[j]=reg[i];
    }
    float v=scalar(acc),factor;
    if constexpr(T==32)factor=inv<4096>(v);
    else {
        __shared__ float sums[T];
        sums[t]=v;
        #pragma unroll
        for(int k=T/2;k>=32;k>>=1){
            __syncthreads();
            if(t<k)sums[t]=v+=sums[t+k];
        }
        if(t<32){
            float s=inv<4096>(v);
            if(!t)sums[0]=s;
        }
        __syncthreads();
        factor=sums[0];
    }
    #pragma unroll
    for(int i=0;i<N;i++)norm[base+i*T]=rescale(reg[i],factor,w[t+i*T]);
}
// Each warp owns one whole head. Pull the other half from lane xor 16.
template<int W>
__global__ void qkv(const P* q,const P* k,const P* v,const P* qw,const P* kw,const P* cos,const P* sin,
                 P* out,P* keys,P* vals,const int64_t* pos,int qs,int ks,P* spareK,P* spareV){
    int wid=blockIdx.x*W+threadIdx.x/32,row=wid/40,h=wid%40,t=threadIdx.x%32;
    bool iskey=h>=32;
    h-=iskey?32:0;
    int slot=iskey && pos?int(pos[row]):row;
    int j=h*32+t;
    int dst=slot*(iskey?256:1024)+j;
    P a=iskey?k[row*ks+j]:q[row*qs+j];
    P w=iskey?kw[j%32]:qw[j%32];
    P c=cos[row*32+t],s=sin[row*32+t];
    if(iskey){
        P value=v[row*ks+j];
        vals[dst]=value;
        if(spareV)spareV[dst]=value;
    }
    float acc[4]={};sq(acc,a);
    P z=rescale(a,inv<128>(scalar(acc)),w);
    P pair;
    #pragma unroll
    for(int i=0;i<2;i++)
        reinterpret_cast<U*>(&pair)[i]=__shfl_xor_sync(0xffffffff,reinterpret_cast<U*>(&z)[i],16);
    auto A=mul(z,c), B=mul(pair,s);
    P norm=t<16?P{__hsub2_rn(A.x,B.x),__hsub2_rn(A.y,B.y)}:add(A,B);
    (iskey?keys:out)[dst]=norm;
    if(iskey&&spareK)spareK[dst]=norm;
}
template<int N,int T>
__global__ void glu(const b* gate,const b* up,b* output,int stride){
    using Type=typename std::conditional<N==8,uint4,typename std::conditional<N==4,uint2,U>::type>::type;
    int col=blockIdx.x*T+threadIdx.x;
    int row=blockIdx.y;
    Type g=reinterpret_cast<const Type*>(gate+row*stride)[col];
    Type u=reinterpret_cast<const Type*>(up+row*stride)[col];
    Type z;
    #pragma unroll
    for(int i=0;i<N;i++){
        float x=float(reinterpret_cast<b*>(&g)[i]);
        reinterpret_cast<b*>(&z)[i]=b(x/(1.f+expf(-x)));
    }
    #pragma unroll
    for(int i=0;i<N/2;i++)reinterpret_cast<b2*>(&z)[i]=__hmul2_rn(reinterpret_cast<b2*>(&z)[i],reinterpret_cast<b2*>(&u)[i]);
    reinterpret_cast<Type*>(output)[row*(12288/N)+col]=z;
}
}
using namespace m10;
extern "C" int norm10(const P*x,const P*s,const P*w,P*res,P*out,int n,cudaStream_t st) {
    #define CALL(T) norm<T><<<n,T,0,st>>>(x,s,w,res,out)
    if(n>=16){CALL(32);}else if(n>=8){CALL(64);}else if(n>=4){CALL(128);}else if(n>=2){CALL(256);}else{CALL(512);}
    #undef CALL
    return cudaGetLastError();
}
extern "C" int rotdup10(const P*q,const P*k,const P*v,const P*qw,const P*kw,const P*c,const P*s,P*o,
                   P*keys,P*vals,const int64_t*pos,int n,int qs,int ks,int warps,P*sk,P*sv,cudaStream_t st) {
    #define CALL(W) qkv<W><<<40*n/W,32*W,0,st>>>(q,k,v,qw,kw,c,s,o,keys,vals,pos,qs/4,ks/4,sk,sv)
    switch(warps){case 1:CALL(1);break;case 2:CALL(2);break;case 4:CALL(4);break;case 8:CALL(8);break;default:return cudaErrorInvalidValue;}
    #undef CALL
    return cudaGetLastError();
}
extern "C" int glu10(const b*g,const b*u,b*y,int n,int stride,int algo,cudaStream_t st){
    #define CALL(L,T) glu<L,T><<<dim3(12288/L/T,n),T,0,st>>>(g,u,y,stride)
    switch(algo){case 1:CALL(2,128);break;case 2:CALL(4,128);break;case 3:CALL(8,128);break;
        case 4:CALL(4,256);break;case 5:CALL(8,256);break;case 6:CALL(2,64);break;default:return cudaErrorInvalidValue;}
    #undef CALL
    return cudaGetLastError();
}

// The production 36x2 views contain 753 rows and 1024 bfloat16 values per row.
template<int B,int UNROLL>
__global__ void __launch_bounds__(B) copy_prefix(uint4* __restrict__ dst,const uint4* __restrict__ src,int dstride,int sstride) {
    constexpr int count=753*128;
    int j=blockIdx.x*B*UNROLL+threadIdx.x;
    dst+=blockIdx.y*dstride;
    src+=blockIdx.y*sstride;
    uint4 vals[UNROLL];
    #pragma unroll
    for(int i=0;i<UNROLL;i++)if(j+i*B<count)vals[i]=__ldcs(src+j+i*B);
    #pragma unroll
    for(int i=0;i<UNROLL;i++)if(j+i*B<count)dst[j+i*B]=vals[i];
}
extern "C" int move10(uint4* dst,const uint4* src,int dr,int sr,int algo,cudaStream_t st){
    #define CASE(I,T,N) case I:copy_prefix<T,N><<<dim3((753*128+T*N-1)/(T*N),72),T,0,st>>>(dst,src,dr/8,sr/8);break
    switch(algo){
        CASE(1,128,1);CASE(2,128,2);CASE(3,128,4);CASE(4,256,1);
        CASE(5,256,2);CASE(6,256,4);CASE(7,512,1);CASE(8,128,8);
        default:return -1;
    }
    #undef CASE
    return cudaGetLastError();
}
