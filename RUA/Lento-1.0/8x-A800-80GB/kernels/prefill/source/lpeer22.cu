// Copyright 2026 The RUAInfer Authors.
// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
using bf = __nv_bfloat16;
using U64=unsigned long long;
__device__ inline U64 now(){U64 v;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(v));return v;}

struct Mail {unsigned seq; unsigned abort; const bf* ptr; bf* dst;};
__device__ unsigned acquire(unsigned* p){
 unsigned v; asm volatile("ld.acquire.sys.global.u32 %0, [%1];":"=r"(v):"l"(p):"memory");return v;
}
__device__ void release(unsigned* p,unsigned v){
 asm volatile("st.release.sys.global.u32 [%0], %1;"::"l"(p),"r"(v):"memory");
}
__global__ void rendezvous(Mail** boxes, int rank, int*state,const bf* ptr,bf* dst){
 int i=threadIdx.x;
 Mail*local=boxes[rank];
 if(local->abort)return;
 __shared__ unsigned target;
 if(i==0){
   target=local->seq+1;
   if(ptr){local->ptr=ptr;local->dst=dst;}
   release(&local->seq,target);
 }
 __syncthreads();
 U64 started=now();
 auto remote=boxes[i];
 while((int)(acquire(&remote->seq)-target)<0){
   if(acquire(&remote->abort)||now()-started>15000000000ULL){
     release(&local->abort,1);state[8]=-100-i;break;
   }
 }
}

namespace planner_ops {
__device__ float reduce(float (&s)[4]) {
    float v=s[0]+s[1]+s[2]+s[3];
    #pragma unroll
    for(int k=16; k; k/=2) v+=__shfl_down_sync(0xffffffff,v,k);
    return rsqrtf(__fmul_rn(__shfl_sync(0xffffffff,v,0),1.f/5120)+1.e-6f);
}

// The decode inboxes begin at byte 128. During Planner Prefill, a
// second pair of pointers fits after Mail in the same reserved header.
struct Extra {
    const bf* input;
    bf* output;
};
static_assert(sizeof(Mail) <= 32 && 32 + sizeof(Extra) <= 128);
__device__ Extra* extra(Mail* p) {
    return reinterpret_cast<Extra*>(reinterpret_cast<char*>(p)+32);
}

// Use the same release/acquire sequence and abort protocol as rendezvous.
// Publish a projection and an earlier, independent down projection together.
__global__ void publish_pair(Mail** boxes, int rank, int* state, const bf* x, bf* dst,
                             const bf* x2, bf* dst2) {
    Mail* local=boxes[rank];
    if (local->abort) return;
    __shared__ unsigned target;
    int i=threadIdx.x;
    if (!i) {
        target=local->seq+1;
        local->ptr=x;
        local->dst=dst;
        extra(local)->input=x2;
        extra(local)->output=dst2;
        release(&local->seq,target);
    }
    __syncthreads();
    U64 started=now();
    Mail* peer=boxes[i];
    while (int(acquire(&peer->seq)-target)<0) {
        if (acquire(&peer->abort) || now()-started>15000000000ULL) {
            release(&local->abort,1);
            state[8]=-100-i;
            break;
        }
    }
}

struct Rows {
    const uint4* skip;
    uint4* residual;
    const float4* weight;
    int count, begin, blocks;
};

// Each global row keeps the same residual owner across every tile and
// layer in this replay. With prefetch, rank 7 handles owner slot 6.
// Each sum still reads all eight inputs in the original FP32 order.
template<int T, bool Paired>
__global__ void normalize(Mail** boxes, int rank, const int* overlap, Rows a, Rows b) {
    constexpr int busy=0;
    if ((busy && rank==6) || boxes[rank]->abort) return;
    int owners=8-busy;
    int owner=rank-(busy && rank==7);
    bool second=Paired && blockIdx.x>=a.blocks;
    int block=blockIdx.x-(second ? a.blocks : 0);
    Rows job=second ? b : a;
    int first=(owner+owners-job.begin%owners)%owners;
    const uint4* src[8];
    uint4* dst[8];
    // The graph fixes each peer's operand pointers. The table is private to
    // a single eight-way capture and materialized before its first replay.
    const auto* peers=reinterpret_cast<const uintptr_t*>(overlap)+(second?16:0);
    #pragma unroll
    for (int j=0;j<8;j++) {
        src[j]=reinterpret_cast<const uint4*>(peers[j]);
        dst[j]=reinterpret_cast<uint4*>(peers[j+8]);
    }

    int t=threadIdx.x;
    __shared__ float4 tile[1280];
    __shared__ float factor;
    float4 v[1280/T];
    for (int row=first+block*owners;row<job.count;row+=job.blocks*owners) {
        int base=row*640+t;
        #pragma unroll
        for (int k=0;k<640/T;k++) {
            int i=base+k*T;
            float sums[8]={};
            #pragma unroll
            for (int j=0;j<8;j++) {
                uint4 x=src[j][i];
                #pragma unroll
                for (int p=0;p<8;p++) sums[p]+=float(reinterpret_cast<bf*>(&x)[p]);
            }

            uint4 skip=job.skip[i],rounded;
            #pragma unroll
            for(int p=0;p<8;++p){
                // 68c2212: round the TP sum alone, add the skip in FP32.
                float val=float(__float2bfloat16(sums[p])) + float(reinterpret_cast<bf*>(&skip)[p]);
                reinterpret_cast<float*>(&v[2*k+p/4])[p%4]=val;
                reinterpret_cast<bf*>(&rounded)[p]=__float2bfloat16(val);
            }
            job.residual[i]=rounded;
            tile[2*(t+k*T)]=v[2*k];
            tile[2*(t+k*T)+1]=v[2*k+1];
        }
        __syncthreads();
        if(t<32) {
            float sum[4]={};
            #pragma unroll
            for(int i=t;i<1280;i+=32) {
                float4 vals=tile[i];
                #pragma unroll
                for(int j=0;j<4;++j) {
                    float f=reinterpret_cast<float*>(&vals)[j];
                    sum[j]+=__fmul_rn(f,f);
                }
            }
            float inv=reduce(sum);
            if(!t)factor=inv;
        }
        __syncthreads();
        #pragma unroll
        for(int k=0;k<640/T;++k) {
            uint4 result;
            #pragma unroll
            for(int l=0;l<2;l++){
                float4 coeff=job.weight[2*(t+k*T)+l];
                #pragma unroll
                for(int j=0;j<4;++j) {
                    float f=reinterpret_cast<float*>(&v[2*k+l])[j]*factor;
                    reinterpret_cast<bf*>(&result)[4*l+j]=__float2bfloat16(f*reinterpret_cast<float*>(&coeff)[j]);
                }
            }
            #pragma unroll
            for (int j=0;j<8;j++) dst[j][base+k*T]=result;
        }
    }
}

// Draft feature taps consume the full unnormalized tensor on every GPU.
__global__ void gather(Mail** boxes, int rank, const uint4* residual,
                       int rows, const int* overlap) {
    constexpr int busy=0;
    if ((busy && rank==6) || boxes[rank]->abort) return;
    int owners=8-busy;
    int owner=rank-(busy && rank==7);
    uint4* dst[8];
    #pragma unroll
    for (int j=0;j<8;j++) dst[j]=reinterpret_cast<uint4*>(boxes[j]->dst);
    // Only the owner reads a row. Its local copy is already final.
    for (int row=blockIdx.x*owners+owner;row<rows;row+=gridDim.x*owners) {
        int i=row*640+threadIdx.x;
        uint4 x=residual[i], y=residual[i+320];
        #pragma unroll
        for (int j=0;j<8;j++) if (j!=rank) {
            dst[j][i]=x;
            dst[j][i+320]=y;
        }
    }
}


// Ranks 1-7 each pull one of every seven stripes and write it to
// all seven receivers. Rank zero sends each input element only once.
__global__ void broadcast(Mail** boxes, int rank, int count) {
    if (boxes[rank]->abort) return;
    const uint2* src=reinterpret_cast<const uint2*>(boxes[0]->ptr);
    uint2* dst[7];
    #pragma unroll
    for (int j=0;j<7;j++)
        dst[j]=reinterpret_cast<uint2*>(boxes[j+1]->dst);
    int stripe=blockIdx.x*7+rank-1;
    for (int i=stripe*blockDim.x+threadIdx.x;i<count;i+=gridDim.x*7*blockDim.x) {
        uint2 value=src[i];
        #pragma unroll
        for (int j=0;j<7;j++) dst[j][i]=value;
    }
}
} // namespace planner_ops

extern "C" int planner_broadcast(Mail** boxes, int rank, int* state, bf* input,
                                 bf* output, int n, cudaStream_t st) {
    if (n%32) return cudaErrorInvalidValue;
    rendezvous<<<1,8,0,st>>>(boxes,rank,state,input,output);
    if (rank) planner_ops::broadcast<<<108,256,0,st>>>(boxes,rank,n/4);
    rendezvous<<<1,8,0,st>>>(boxes,rank,state,nullptr,nullptr);
    return cudaGetLastError();
}

extern "C" int planner_reduce(Mail** boxes, int rank, int* state, const int* overlap,
                              const bf* x, bf* out, const uint4* skip, uint4* residual,
                              const float4* weight, int rows, int begin, int blocks,
                              const bf* x2, bf* out2, const uint4* skip2, uint4* residual2,
                              const float4* weight2, int rows2, int begin2, int blocks2,
                              cudaStream_t st) {
    using namespace planner_ops;
    Rows a{skip,residual,weight,rows,begin,blocks};
    Rows b{skip2,residual2,weight2,rows2,begin2,blocks2};
    if (x2) {
        rendezvous<<<1,8,0,st>>>(boxes,rank,state,nullptr,nullptr);
        normalize<320,true><<<blocks+blocks2,320,0,st>>>(boxes,rank,overlap,a,b);
    } else {
        rendezvous<<<1,8,0,st>>>(boxes,rank,state,nullptr,nullptr);
        normalize<320,false><<<blocks,320,0,st>>>(boxes,rank,overlap,a,b);
    }
    rendezvous<<<1,8,0,st>>>(boxes,rank,state,nullptr,nullptr);
    return cudaGetLastError();
}

extern "C" int planner_gather(Mail** boxes, int rank, int* state, const int* overlap,
                              const bf* src, bf* dst, int rows, cudaStream_t st) {
    if (src!=dst) return cudaErrorInvalidValue;
    rendezvous<<<1,8,0,st>>>(boxes,rank,state,src,dst);
    planner_ops::gather<<<36,320,0,st>>>(
        boxes,rank,reinterpret_cast<const uint4*>(src),rows,overlap);
    rendezvous<<<1,8,0,st>>>(boxes,rank,state,nullptr,nullptr);
    return cudaGetLastError();
}
