// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>
#include <cuda_bf16.h>

// Vision QKV or O. SM80 K32 stages, column-major CTA grid and packed channel pairs.
namespace vision_qkv30 {
using U=unsigned;
using V=uint4;
__device__ __forceinline__ V load(const V* in){
    V v;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":
       "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"r"(unsigned(__cvta_generic_to_shared(in))):"memory");
    return v;
}
__device__ __forceinline__ void mul(float* acc,V a,U x,U y){
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3])
        : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(x),"r"(y));
}


// X is row-major. The K=768 projection stores contiguous 64 x 32
// panels. Each MLP weight row keeps its full K stride.
// The XOR swaps 16-byte vectors inside each shared-memory row.
template<int M,int T,int K,int N>
struct Fetch {
    static_assert((M*4)%T==0 && (N*4)%T==0);
    static constexpr int X=M*4/T,W=N*4/T;
    U out;
    unsigned long long src[X+W];
    __device__ __forceinline__ Fetch(V* sm,const V* x,const V* w) {
        int t=threadIdx.x;
        out=__cvta_generic_to_shared(sm+(t^((t/8)%4)));
        #pragma unroll
        for(int i=0;i<X;i++)
            src[i]=reinterpret_cast<unsigned long long>(x+min((i*T+t)/4,3644-int(blockIdx.x)*M)*(K/8)+t%4);
        #pragma unroll
        for(int i=0;i<W;i++){
            int index=i*T+t;
            int off=K==768 ? (index/256)*24*256+index%256 : (index/4)*(K/8)+t%4;
            src[X+i]=reinterpret_cast<unsigned long long>(w+off);
        }
    }
    __device__ __forceinline__ void issue(int stage,bool active) {
        U base=out+stage*(M+N)*64;
        if(active){
            #pragma unroll
            for(int i=0;i<X+W;i++)
                asm volatile("cp.async.cg.shared.global [%0],[%1],16;" ::
                             "r"(base+i*T*16),"l"(src[i]):"memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
        #pragma unroll
        for(int i=0;i<X+W;i++)src[i]+=(i<X || K!=768) ? 64 : 4096;
    }
};

template<int M,int WM,int N,int S,int Uroll,int Pre, int K=1152>
__global__ void product(const V* __restrict__ x,const V* __restrict__ w,V* y,
                        const __nv_bfloat16* __restrict__ biast,const __nv_bfloat16* __restrict__ table,int post){
    constexpr int WMG=M/WM,T=WMG*(N/64)*32,Size=(M+N)*4,F=WM/16;
    extern __shared__ __align__(16) char data[];
    auto sm=reinterpret_cast<V*>(data);
    int lane=threadIdx.x%32,warp=threadIdx.x/32;
    // Consecutive CTAs reuse one weight tile.
    int m=blockIdx.x*M,n=blockIdx.y*N;
    int mr=warp%WMG*WM,nc=warp/WMG*64;
    int ri=lane%16*4+(lane/16^((lane/2)%4));
    int bi=(lane%8+(lane/16)*8)*4+((lane/8)%2^((lane/2)%4));
    Fetch<M,T,K,N> fetch(sm,x+m*(K/8),w+n*(K/8));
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
    for(int i=0;i<4;i++)bx[i]=load(sm+bi+M*4+nc*4+64*i);
    int curr=0,into=S-1;
    // K=1152 has 36 stages. Unroll four at a time. The larger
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
        for(int i=0;i<4;i++)by[i]=load(sm+curr*Size+(bi^2)+M*4+nc*4+64*i);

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
        for(int i=0;i<4;i++)bx[i]=load(sm+after*Size+bi+M*4+nc*4+64*i);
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
    for(int g=0;g<2;g++) {
        int col=(n+nc)/8+4*g+lane%4;
        if(col>=(post?144:432)) continue;
        uint4 bias=reinterpret_cast<const uint4*>(biast)[col];
        #pragma unroll
        for(int i=0;i<F;i++){
            #pragma unroll
            for(int j=0;j<2;j++){
                int row=m+mr+i*16+j*8+lane/4;
                if(row>=3645)continue;
                uint4 val;
                #pragma unroll
                for(int z=0;z<8;z++){
                    float dot=sum[i][4*g+z/2][2*j+z%2];
                    float bv=float(reinterpret_cast<B*>(&bias)[z]);
                    B rounded=B(dot+bv);
                    reinterpret_cast<B*>(&val)[z]=rounded;
                }
                y[row*(post?144:432)+col]=val;
            }
        }
    }
}
}
extern "C" int vqkv30(const uint4*x,const uint4*w,uint4*y,const __nv_bfloat16*bias,const __nv_bfloat16*table,int code,cudaStream_t st){
    using namespace vision_qkv30;
    #define C(id,M,A,N,D,R,P) case id:{ constexpr int size=(M+N)*64*D; \
      auto rc=cudaFuncSetAttribute(product<M,A,N,D,R,P>,cudaFuncAttributeMaxDynamicSharedMemorySize,size);if(rc)return rc; \
      product<M,A,N,D,R,P><<<dim3((3645+M-1)/M,((code>=100?1152:3456)+N-1)/N),32*(M/A)*(N/64),size,st>>>(x,w,y,bias,table,code/100); break;}
    switch(code%100){
        C(0,128,64,128,4,4,0)
        C(1,128,64,128,4,1,0)
        C(2,128,64,128,3,3,1)
        C(3,128,64,128,5,1,1)
        C(4,128,64,256,4,1,1)
        C(5,128,64,256,3,3,0)
        C(6,128,64,256,4,2,1)
        C(7,128,64,128,4,4,1)
        C(8,128,64,128,5,2,0)
        C(9,64,32,128,4,2,1)
        C(10,128,64,128,4,1,1)
        C(11,128,64,128,6,1,0)
        C(12,128,64,128,6,1,1)
        C(13,128,64,128,3,1,0)
        C(14,128,64,128,3,1,1)
        C(15,128,64,128,5,1,0)
        C(16,128,64,256,4,1,0)
        C(17,64,64,256,5,1,0)
        default:return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
