// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>
#include <cuda_bf16.h>

// Planner TP8 GEMMs with four shared-memory stages of 32 K values.
// K=768 projects the head output, K=5120 fuses gate/up with SwiGLU,
// and K=2176 projects the result back to 5120 channels.
namespace planner_project {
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
            src[i]=reinterpret_cast<unsigned long long>(x+((i*T+t)/4)*(K/8)+t%4);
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

template<int M,int WM,int K=768,int N=128,int S=4,int Pre=0,int Rolls=1>
__global__ void product(const V* __restrict__ x,const V* __restrict__ w,V* y,
                        const float* __restrict__ table){
    static_assert((K==768 && N==128) || (K==5120 && N%64==0) || (K==2176 && N%64==0));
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
    // K=2176 has 68 stages. Unroll four at a time. The larger
    // gate/up tile delays its copy until the first set of MMAs.
    constexpr int rolls=Rolls;
    #pragma unroll rolls
    for(int block=0;block<K/32;block++){
        V* p=sm+curr*Size+(ri^2);
        int next=block+S-1;
        int after=curr==S-1?0:curr+1;
        if constexpr(!Pre)fetch.issue(into,next<K/32);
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
        if constexpr(Pre)fetch.issue(into,next<K/32);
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

    // The packed weight permutation makes four adjacent MMA output
    // pairs contiguous, so each lane stores one vector at a time.
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    #pragma unroll
    for(int i=0;i<F;i++){
        #pragma unroll
        for(int j=0;j<2;j++){
            int row=m+mr+i*16+j*8+lane/4;
            #pragma unroll
            for(int g=0;g<2;g++){
                int col=(n+nc)/8+4*g+lane%4;
                if constexpr(K==5120){
                    // Packed columns alternate gate and up. Round both to
                    // BF16 before the FP32 SiLU lookup and FP32 multiplication.
                    uint2 value;
                    #pragma unroll
                    for(int z=0;z<4;z++){
                        auto a=__float2bfloat16_rn(sum[i][4*g+z][2*j]);
                        auto b=__float2bfloat16_rn(sum[i][4*g+z][2*j+1]);
                        auto t=__ldg(table+__bfloat16_as_ushort(a));
                        reinterpret_cast<__nv_bfloat16*>(&value)[z]=__float2bfloat16(float(b)*t);
                    }
                    reinterpret_cast<uint2*>(y)[row*544+col]=value;
                } else {
                    uint4 value;
                    #pragma unroll
                    for(int z=0;z<4;z++){
                        auto a=__floats2bfloat162_rn(sum[i][4*g+z][2*j],sum[i][4*g+z][2*j+1]);
                        reinterpret_cast<__nv_bfloat162*>(&value)[z]=a;
                    }
                    y[row*640+col]=value;
                }
            }
        }
    }
}


template<int K>
int launch20(const V*x,const V*w,V*y,int rows,const float*table,int algo,cudaStream_t st){
    constexpr int C=K==5120 ? 4352 : 5120;
    #define TRY(ID,M,A,N,S,P,R) case ID:{if(rows%M || C%N)return cudaErrorInvalidValue; constexpr int size=(M+N)*64*S; \
       auto rc=cudaFuncSetAttribute(product<M,A,K,N,S,P,R>,cudaFuncAttributeMaxDynamicSharedMemorySize,size);if(rc)return rc; \
       product<M,A,K,N,S,P,R><<<dim3(rows/M,C/N),32*(M/A)*(N/64),size,st>>>(x,w,y,table);break;}
    switch(algo){
        TRY(0,128,64,128,3,0,1)
        TRY(1,128,64,128,3,1,1)
        TRY(2,128,64,128,4,0,1)
        TRY(3,128,64,128,4,1,1)
        TRY(4,128,64,128,5,0,1)
        TRY(5,128,64,128,5,1,1)
        TRY(6,128,64,128,6,0,1)
        TRY(7,128,64,128,6,1,1)
        TRY(8,128,64,256,3,0,1)
        TRY(9,128,64,256,3,1,1)
        TRY(10,128,64,256,4,0,1)
        TRY(11,128,64,256,4,1,1)
        TRY(12,128,64,256,5,0,1)
        TRY(13,128,64,256,5,1,1)
        TRY(14,128,64,256,6,0,1)
        TRY(15,128,64,256,6,1,1)
        TRY(16,128,64,128,4,0,2)
        TRY(17,128,64,128,4,1,2)
        TRY(18,128,64,128,4,0,4)
        TRY(19,128,64,128,4,1,4)
        TRY(20,192,48,128,3,0,1)
        TRY(21,192,48,128,3,1,1)
        TRY(22,192,48,128,4,0,1)
        TRY(23,192,48,128,4,1,1)
        TRY(24,256,64,128,3,0,1)
        TRY(25,256,64,128,3,1,1)
        TRY(26,256,64,128,4,0,1)
        TRY(27,256,64,128,4,1,1)
        TRY(28,96,48,128,3,0,1)
        TRY(29,96,48,128,3,1,1)
        TRY(30,96,48,128,4,0,1)
        TRY(31,96,48,128,4,1,1)

        default:return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
}
extern "C" int mlp20(const uint4*x,const uint4*w,uint4*y,int rows,const float*table,int k,int code,cudaStream_t st){
    if(k==5120)return planner_project::launch20<5120>(x,w,y,rows,table,code,st);
    if(k==2176)return planner_project::launch20<2176>(x,w,y,rows,table,code,st);
    return cudaErrorInvalidValue;
}
