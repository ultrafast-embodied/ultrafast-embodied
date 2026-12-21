// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>
#include <cuda_bf16.h>

// Molmo GU and SiLU. SM80 K32 stages, column-major CTA grid and packed channel pairs.
namespace prefill_gu32 {
using U=unsigned;
using V=uint4;
__device__ __forceinline__ V load(const V* in){
    V v;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":
       "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"r"(unsigned(__cvta_generic_to_shared(in))):"memory");
    return v;
}
__device__ __forceinline__ V load_t(const V* in){
    V v;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3},[%4];":
       "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"r"(unsigned(__cvta_generic_to_shared(in))):"memory");
    return v;
}
__device__ __forceinline__ void mul(float* acc,V a,U x,U y){
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3])
        : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(x),"r"(y));
}


// X is row-major. W is the same contiguous [4096,24576] weight used by cuBLASLt.
// The XOR swaps 16-byte vectors inside each shared-memory row.
template<int M,int T,int K,int N>
struct Fetch {
    static_assert((M*4)%T==0 && (N*4)%T==0);
    static constexpr int X=M*4/T,W=N*4/T;
    U out,outW;
    unsigned long long src[X+W];
    __device__ __forceinline__ Fetch(V* sm,const V* x,const V* w,int rows) {
        int t=threadIdx.x;
        out=__cvta_generic_to_shared(sm+(t^((t/8)%4)));
        #pragma unroll
        for(int i=0;i<X;i++)
            src[i]=reinterpret_cast<unsigned long long>(x+min((i*T+t)/4,rows-1-int(blockIdx.x)*M)*(K/8)+t%4);
        constexpr int L=N/8;
        outW=__cvta_generic_to_shared(sm+M*4+(t^((t/L)%8)));
        #pragma unroll
        for(int i=0;i<W;i++){
            int index=i*T+t,col=index%L;
            int off=(index/L)*3072+(col%(L/2))+(col>=L/2?1536:0);
            src[X+i]=reinterpret_cast<unsigned long long>(w+off);
        }
    }
    __device__ __forceinline__ void issue(int stage,bool active) {
        U base=stage*(M+N)*64;
        if(active){
            #pragma unroll
            for(int i=0;i<X+W;i++)
                asm volatile("cp.async.cg.shared.global [%0],[%1],16;" ::
                             "r"(base+(i<X?out+i*T*16:((outW+(i-X)*T*16)^((((i-X)*T/(N/8))%8)*16)))),"l"(src[i]):"memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
        #pragma unroll
        for(int i=0;i<X+W;i++)src[i]+=i<X ? 64 : 32*24576*2;
    }
};

template<int M,int WM,int N,int S,int Uroll,int Pre, int K=4096>
__global__ void product(const V* __restrict__ x,const V* __restrict__ w,V* y,
                        int rows,const __nv_bfloat16* lut){
    constexpr int WMG=M/WM,T=WMG*(N/64)*32,Size=(M+N)*4,F=WM/16;
    extern __shared__ __align__(16) char data[];
    auto sm=reinterpret_cast<V*>(data);
    int lane=threadIdx.x%32,warp=threadIdx.x/32;
    // Consecutive CTAs reuse one weight tile.
    int m=blockIdx.x*M,n=blockIdx.y*N;
    int mr=warp%WMG*WM,nc=warp/WMG*64;
    int ri=lane%16*4+(lane/16^((lane/2)%4));
    Fetch<M,T,K,N> fetch(sm,x+m*(K/8),w+n/16,rows);
    int bi[4];
    #pragma unroll
    for(int i=0;i<4;i++)bi[i]=M*4+(lane%16)*(N/8)+(((lane/16)*(N/16)+nc/16+i)^(lane%8));
    float sum[F][8][4]={};
    #pragma unroll
    for(int i=0;i<S-1;i++)fetch.issue(i,true);
    asm volatile("cp.async.wait_group %0;"::"n"(S-2):"memory");
    __syncthreads();
    // Each stage is two consecutive K=16 fragments. Keep the second
    // fragment live across the barrier that releases the current stage.
    V ax[F],bx[4],ay[F],by[4];
    #pragma unroll
    for(int i=0;i<F;i++)ax[i]=load(sm+ri+mr*4+64*i);
    #pragma unroll
    for(int i=0;i<4;i++)bx[i]=load_t(sm+bi[i]);
    int curr=0,into=S-1;
    // K=4096. The larger
    // gate/up tile delays its copy until the first set of MMAs.
    constexpr int rolls=Uroll;
    #pragma unroll rolls
    for(int block=0;block<K/32;block++){
        V* p=sm+curr*Size+(ri^2);
        int next=block+S-1;
        int after=curr==S-1?0:curr+1;
        if constexpr(Pre==0)fetch.issue(into,next<K/32);
        V* q=sm+after*Size+ri;
        #pragma unroll
        for(int i=0;i<F;i++)ay[i]=load(p+mr*4+64*i);
        #pragma unroll
        for(int i=0;i<4;i++)by[i]=load_t(sm+curr*Size+bi[i]+2*N);

        #pragma unroll
        for(int i=0;i<F;i++){
            #pragma unroll
            for(int j=0;j<4;j++){
                int c=i%2?3-j:j;
                mul(sum[i][2*c],ax[i],bx[c].x,bx[c].y);
                mul(sum[i][2*c+1],ax[i],bx[c].z,bx[c].w);
            }
        }
        if constexpr(Pre==1)fetch.issue(into,next<K/32);
        asm volatile("cp.async.wait_group %0;"::"n"(S-2):"memory");
        __syncthreads();
        #pragma unroll
        for(int i=0;i<F;i++)ax[i]=load(q+mr*4+64*i);
        #pragma unroll
        for(int i=0;i<4;i++)bx[i]=load_t(sm+after*Size+bi[i]);
        #pragma unroll
        for(int i=0;i<F;i++){
            #pragma unroll
            for(int j=0;j<4;j++){
                int c=i%2?3-j:j;
                mul(sum[i][2*c],ay[i],by[c].x,by[c].y);
                mul(sum[i][2*c+1],ay[i],by[c].z,by[c].w);
            }
        }
        into=curr;curr=after;
    }


    asm volatile("cp.async.wait_group 0;" ::: "memory");
    using B=__nv_bfloat16;
    #pragma unroll
    for(int i=0;i<F;i++){
        #pragma unroll
        for(int j=0;j<2;j++){
            int row=m+mr+i*16+j*8+lane/4;
            if(row>=rows)continue;
            #pragma unroll
            for(int g=0;g<4;g++) {
                int col=(n+nc)/4+4*g+lane%4;
                B a=B(sum[i][2*g][2*j]);
                B b=B(sum[i][2*g][2*j+1]);
                auto up=__floats2bfloat162_rn(sum[i][2*g+1][2*j],sum[i][2*g+1][2*j+1]);
                auto silu=__halves2bfloat162(__ldg(lut+__bfloat16_as_ushort(a)),__ldg(lut+__bfloat16_as_ushort(b)));
                reinterpret_cast<__nv_bfloat162*>(y)[row*6144+col]=__hmul2_rn(silu,up);
            }
        }
    }
}
}
__global__ void tab32(__nv_bfloat16* tab){
    unsigned i=blockIdx.x*256+threadIdx.x;
    float x=float(__ushort_as_bfloat16(i));
    tab[i]=__nv_bfloat16(x/(1.f+expf(-x)));
}
extern "C" int silu32(__nv_bfloat16* tab,cudaStream_t st){
    tab32<<<256,256,0,st>>>(tab);
    return cudaGetLastError();
}
extern "C" int mgu32(const uint4*x,const uint4*w,uint4*y,int rows,int code,const __nv_bfloat16* lut,cudaStream_t st){
    if(rows!=753 && rows!=231)return cudaErrorInvalidValue;
    using namespace prefill_gu32;
    #define C(id,M,A,N,D,R,P) case id:{ constexpr int size=(M+N)*64*D; \
      auto rc=cudaFuncSetAttribute(product<M,A,N,D,R,P>,cudaFuncAttributeMaxDynamicSharedMemorySize,size);if(rc)return rc; \
      product<M,A,N,D,R,P><<<dim3((rows+M-1)/M,24576/N),32*(M/A)*(N/64),size,st>>>(x,w,y,rows,lut); break;}
    switch(code){
        C(0,128,64,128,3,1,0)
        C(1,128,64,128,3,1,1)
        C(2,128,64,128,4,1,0)
        C(3,128,64,128,4,1,1)
        C(4,128,64,128,5,1,0)
        C(5,128,64,128,5,1,1)
        C(6,128,64,128,6,1,0)
        C(7,128,64,128,6,1,1)
        C(8,128,64,128,7,1,0)
        C(9,128,64,128,7,1,1)
        C(10,128,64,256,3,1,0)
        C(11,128,64,256,3,1,1)
        C(12,128,64,256,4,1,0)
        C(13,128,64,256,4,1,1)
        C(14,128,64,256,5,1,0)
        C(15,128,64,256,5,1,1)
        C(16,128,64,256,6,1,0)
        C(17,128,64,256,6,1,1)
        default:return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
