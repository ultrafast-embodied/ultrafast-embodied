// Copyright 2026 The RUAInfer Authors.
// SPDX-License-Identifier: Apache-2.0
// Each rank publishes a pointer in its own NVLink-visible mailbox. The second
// barrier protects the input tensor against reuse by the graph memory pool.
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
__global__ void collective(Mail** boxes,int rank,bf* out,int n,int mode){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=n||boxes[rank]->abort)return;
 if(mode==3){if(rank==0)out[i]=boxes[1]->ptr[i];return;}
 if(mode==1){out[i]=boxes[0]->ptr[i];return;}
 if(mode==2){out[i]=boxes[i/(n/8)]->ptr[i%(n/8)];return;}
 float value=0;
 #pragma unroll
 for(int j=0;j<8;j++)value+=__bfloat162float(boxes[j]->ptr[i]);
 out[i]=__float2bfloat16(value);
}
// For large prompt matrices each rank sums one contiguous eighth in
// rank order and writes it to all destinations. Disjoint slices allow
// direct peer stores and avoid eight redundant reductions. The small
// decode path retains its full local grid for latency.
__global__ void scatter_sum(Mail** boxes,int rank,int pairs){
 int local=blockIdx.x*blockDim.x+threadIdx.x;
 if(local>=pairs||boxes[rank]->abort)return;
 int i=rank*pairs+local;
 float2 acc=make_float2(0,0);
 #pragma unroll
 for(int j=0;j<8;j++){
   float2 v=__bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(boxes[j]->ptr)[i]);
   acc.x+=v.x; acc.y+=v.y;
 }
 auto pair=__floats2bfloat162_rn(acc.x,acc.y);
 #pragma unroll
 for(int j=0;j<8;j++)reinterpret_cast<__nv_bfloat162*>(boxes[j]->dst)[i]=pair;
}
// Plain reductions use 20 stripes. Fused reductions use 8 rows. Each
// CTA writes its own stripe to eight inboxes, then reduces its local
// copies in rank order. The next launch cannot finish until every peer
// has consumed the previous stripe, so two alternating buffers suffice.
// Separate epochs for the 20-stripe exchange and 8-row RMSNorm.
template<int Width>
struct alignas(128) Inbox {
 unsigned seq, ready[8];
 alignas(128) uint4 data[2][8][Width];
};
constexpr int norm_offset=128 + 20*sizeof(Inbox<256>);
static_assert(norm_offset + 8*sizeof(Inbox<640>) <= 4*1024*1024);
template<int Width>
__device__ Inbox<Width>* inbox(Mail* mail){
 constexpr int offset=Width==256?128:norm_offset;
 return reinterpret_cast<Inbox<Width>*>(reinterpret_cast<char*>(mail)+offset)+blockIdx.x;
}
template<int Width>
__global__ void decode_sum(Mail** boxes,int rank,int* state,const uint4* in,uint4* out,
                           const uint4* skip=nullptr,const float* weight=nullptr,bf* norm=nullptr){
 int lane=threadIdx.x;
 int i=blockIdx.x*blockDim.x+lane;
 auto* base=boxes[rank];
 auto* local=inbox<Width>(base);
 __shared__ unsigned target, stopped;
 if(!lane){
    stopped=acquire(&base->abort);
    target=++local->seq;
 }
 uint4 v=in[i];
 __syncthreads();
 if(stopped)return;
 unsigned slot=target&1;
 #pragma unroll
 for(int j=0;j<8;j++)inbox<Width>(boxes[j])->data[slot][rank][lane]=v;
 __syncthreads();
 if(lane<8){
    release(&inbox<Width>(boxes[lane])->ready[rank],target);
    U64 started=now();
    while((int)(acquire(&local->ready[lane])-target)<0){
       if(acquire(&boxes[lane]->abort)||now()-started>15000000000ULL){
          release(&base->abort,1);atomicCAS(state+8,0,-300-lane);break;
       }
    }
 }
 __syncthreads();
 float sum[8]={};
 #pragma unroll
 for(int j=0;j<8;j++){
   uint4 p=local->data[slot][j][lane];
   #pragma unroll
   for(int k=0;k<8;k++)sum[k]+=__bfloat162float(reinterpret_cast<bf*>(&p)[k]);
 }
 #pragma unroll
 for(int k=0;k<8;k++)reinterpret_cast<bf*>(&v)[k]=__float2bfloat16(sum[k]);
 out[i]=v;
}
// A 64-bit, naturally aligned P2P store publishes two BF16 values with
// their generation. Each receiver observes payload and epoch together.
// Two alternating slots are sufficient because entering epoch N+2 requires
// every rank to have sent epoch N+1, hence finished all reads at epoch N.
// Four independent square-sum chains per logical RMS lane. Map the
// chains to 64, 128 or 256 physical threads without changing arithmetic.
namespace rms_chains {
template<int THREADS,int MODE,int UNROLL>
__device__ __forceinline__ float factor(const bf* tile,float* tmp) {
    constexpr int C=256/THREADS, WIDTH=THREADS/64;
    int t=threadIdx.x;
    if(t<THREADS){
        int j=MODE==1?((t%64)*WIDTH+t/64):t;
        float sum[C]={};
        #pragma unroll UNROLL
        for(int i=0;i<20;i++){
            if constexpr(C==1){
                float f=float(tile[256*i+j]);
                sum[0]+=f*f;
            }else if constexpr(C==2){
                float2 f=__bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(tile)[128*i+j]);
                sum[0]+=f.x*f.x;
                sum[1]+=f.y*f.y;
            }else{
                uint2 z=reinterpret_cast<const uint2*>(tile)[64*i+j];
                float2 f=__bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&z.x));
                float2 g=__bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&z.y));
                sum[0]+=f.x*f.x;
                sum[1]+=f.y*f.y;
                sum[2]+=g.x*g.x;
                sum[3]+=g.y*g.y;
            }
        }
        if constexpr(MODE==1){
            #pragma unroll
            for(int i=0;i<C;i++)tmp[(t/64*C+i)*64+t%64]=sum[i];
            asm volatile("bar.sync 1, %0;"::"n"(THREADS):"memory");
            if(t<32){
                float v=tmp[t]+tmp[t+64]+tmp[t+128]+tmp[t+192];
                float u=tmp[t+32]+tmp[t+96]+tmp[t+160]+tmp[t+224];
                v+=u;
                #pragma unroll
                for(int k=16;k;k/=2)v+=__shfl_down_sync(0xffffffff,v,k);
                if(t==0)tmp[0]=rsqrtf(__fmul_rn(v,1.f/5120)+1.e-6f);
            }
        }else{
            float a=sum[0];
            if constexpr(WIDTH==4){
                float b=__shfl_down_sync(0xffffffff,a,1);
                float c=__shfl_down_sync(0xffffffff,a,2);
                float d=__shfl_down_sync(0xffffffff,a,3);
                a=a+b+c+d;
            }else if constexpr(WIDTH==2){
                float c=__shfl_down_sync(0xffffffff,a,1);
                float d=__shfl_down_sync(0xffffffff,sum[1],1);
                a=a+sum[1]+c+d;
            }else a=a+sum[1]+sum[2]+sum[3];
            if(!(t%WIDTH))tmp[t/WIDTH]=a;
            asm volatile("bar.sync 1, %0;"::"n"(THREADS):"memory");
            if(t<32){
                float v=tmp[t]+tmp[t+32];
                #pragma unroll
                for(int k=16;k;k/=2)v+=__shfl_down_sync(0xffffffff,v,k);
                if(t==0)tmp[0]=rsqrtf(__fmul_rn(v,1.f/5120)+1.e-6f);
            }
        }
    }
    __syncthreads();
    return tmp[0];
}
}

namespace pair_ring {
struct alignas(128) Row {
    unsigned seq;
    alignas(128) U64 scatter[2][8][320];
    alignas(128) U64 gather[2][8][320];
};
constexpr int offset=norm_offset+8*sizeof(Inbox<640>);
static_assert(offset+8*sizeof(Row)<=4*1024*1024);
__device__ __forceinline__ Row* row(Mail* m,int r) {
    return reinterpret_cast<Row*>(reinterpret_cast<char*>(m)+offset)+r;
}
// This helper interleaves two neighboring query rows. Each 64-bit
// value still carries the complete generation for its own BF16 pair.
// Pairwise 128-bit stores do not require 128-bit atomicity.
template<int REGION>
struct RowStripe {
    static_assert(REGION==160 || REGION==32 || REGION==8 || REGION==4);
    __device__ static __forceinline__ U64* cell(Mail* m,int r,int gen_slot,int src,int p){
        int group=p/(2*REGION);
        int bank=(p/REGION)%2;
        int index=group*REGION+p%REGION;
        return &row(m,(r&~1)+bank)->scatter[gen_slot][src][index*2+(r&1)];
    }
    // A reader of one physical bank can also handle both original rows.
    __device__ static __forceinline__ int channel(int t,int r){
        return (t/(2*REGION))*(REGION*2)+(r&1)*REGION+((t/2)%REGION);
    }
    __device__ static __forceinline__ int first(int k,int r){
        return (k/REGION)*(REGION*2)+(r&1)*REGION+k%REGION;
    }
};
using Route=RowStripe<32>;
__device__ __forceinline__ void send(U64* p,unsigned v,unsigned gen) {
    U64 u=(U64(gen)<<32)|v;
    asm volatile("st.relaxed.sys.global.u64 [%0],%1;"::"l"(p),"l"(u):"memory");
}
__device__ __forceinline__ U64 peek(const U64* p) {
    U64 u;
    asm volatile("ld.relaxed.sys.global.u64 %0,[%1];":"=l"(u):"l"(p):"memory");
    return u;
}
template<int N,int Delta>
__device__ __forceinline__ void load_all(unsigned (&dst)[N],const U64* p,unsigned gen,Mail* base,int* state,U64 started,int own=-1,unsigned local_value=0){
    unsigned it=0;
    while(true){
        U64 x[N];
        #pragma unroll
        for(int j=0;j<N;j++)x[j]=j==own?((U64(gen)<<32)|local_value):peek(p+j*Delta);
        bool ok=true;
        #pragma unroll
        for(int j=0;j<N;j++){
            ok&=unsigned(x[j]>>32)==gen;
            dst[j]=unsigned(x[j]);
        }
        if(__all_sync(0xffffffff,ok))return;
        if((++it&127)==0){
            if(__any_sync(0xffffffff, acquire(&base->abort) || now()-started>15000000000ULL)){
                if(threadIdx.x%32==0){release(&base->abort,1);atomicCAS(state+8,0,-402);}
                return;
            }
        }
    }
}

// The four original FP32 chains are accumulated in order. BF16
// residual values are converted once, beside the addition. Staged
// squares use FP32 throughout.
template<int U,bool SQUARED>
__device__ __forceinline__ float factor_values(const float* x,float* tmp){
    int t=threadIdx.x;
    if(t<256){
        float a=0;
        #pragma unroll U
        for(int i=0;i<20;i++){
            float v=x[i*256+t];
            a+=SQUARED?v:__fmul_rn(v,v);
        }
        float b=__shfl_down_sync(0xffffffff,a,1);
        float c=__shfl_down_sync(0xffffffff,a,2);
        float d=__shfl_down_sync(0xffffffff,a,3);
        if(!(t%4))tmp[t/4]=a+b+c+d;
    }
    __syncthreads();
    // Replicate the same 64-value butterfly in each consumer warp.
    int l=t%32;
    float s=tmp[l]+tmp[l+32];
    #pragma unroll
    for(int j=16;j;j/=2)s+=__shfl_xor_sync(0xffffffff,s,j);
    
    return rsqrtf(__fmul_rn(s,1.f/5120)+1.e-6f);

}
template<bool DIRECT,int DEVICE=-1>
__global__ __launch_bounds__(640,1) void reduce_row(Mail** boxes,int device,int* state,const uint4* in,uint4* out,
                           const uint4* skip,const float* weight,bf* norm,Mail* self=nullptr){
    const int rank=DEVICE>=0?DEVICE:device;
    int lane=threadIdx.x, r=blockIdx.x;
    Mail* base=DIRECT?self:boxes[rank];
    Row* local=row(base,r);
    __shared__ unsigned target, stopped;
    if(lane==0){
        stopped=acquire(&base->abort);
        target=++local->seq;
    }
    int l=lane%320, owner=lane/320;
    __shared__ unsigned own[320];
    unsigned localpair=0;
    if(lane<320)localpair=reinterpret_cast<const unsigned*>(in)[r*2560+rank*320+lane];
    __syncthreads();
    if(stopped)return;
    unsigned gen=target, slot=gen&1;
    U64 started=now();
    if(lane<320){
        // Keep the local slice as a direct read of the supplied block output.
        unsigned x=localpair;
        unsigned remote[8];
        load_all<8,320>(remote,Route::cell(base,r,slot,0,lane),gen,base,state,started,rank,x);
        float a=0.f,b=0.f;
        #pragma unroll
        for(int j=0;j<8;j++){
            unsigned x=remote[j];
            float2 z=__bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&x));
            a+=z.x; b+=z.y;
        }
        auto sum=__floats2bfloat162_rn(a,b);
        own[lane]=*reinterpret_cast<unsigned*>(&sum);
        #pragma unroll
        for(int j=0;j<8;j++)
            if(j!=rank)send(&row(boxes[j],r)->gather[slot][rank][lane],*reinterpret_cast<unsigned*>(&sum),gen);
    }
    __syncthreads();
    unsigned residuals[4];
    float2 weights[4];
    #pragma unroll
    for(int j=0;j<4;j++){
        residuals[j]=reinterpret_cast<const unsigned*>(skip)[r*2560+lane+j*640];
        if(weight)weights[j]=reinterpret_cast<const float2*>(weight)[lane+j*640];
    }
    unsigned reduced[4];
    load_all<4,640>(reduced,&local->gather[slot][owner][l],gen,base,state,started,owner==(rank&1)?rank/2:-1,own[l]);
    __shared__ float2 tile[2560];
    float2 lane_values[4];
    #pragma unroll
    for(int k=0;k<4;k++){
        // The collective rounds once to BF16. Accumulate the skip in
        // FP32 for normalization, independently of the next BF16 residual.
        float2 x=__bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&reduced[k]));
        float2 y=__bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&residuals[k]));
        float2 pair=make_float2(x.x+y.x,x.y+y.y);
        int i=r*2560+lane+k*640;
        if(norm){
            lane_values[k]=pair;
            tile[lane+k*640]=pair;
            reinterpret_cast<__nv_bfloat162*>(out)[i]=__floats2bfloat162_rn(pair.x,pair.y);
        }else{
            reinterpret_cast<float2*>(out)[i]=pair;
        }
    }
    if(!norm)return;
    __shared__ float red[64];
    __syncthreads();
    float inv=factor_values<20,0>(reinterpret_cast<const float*>(tile),red);
    #pragma unroll
    for(int k=0;k<4;k++){
        float2 a=lane_values[k];
        reinterpret_cast<__nv_bfloat162*>(norm)[r*2560+lane+k*640]=
            __floats2bfloat162_rn(a.x*inv*weights[k].x,a.y*inv*weights[k].y);
    }
}
}  // namespace pair_ring

extern "C" int exchange_norm(Mail** boxes,int rank,int*state,uint4*input,uint4*skip,
                             float*weight,uint4*residual,bf*norm,cudaStream_t st){
 pair_ring::reduce_row<false><<<8,640,0,st>>>(boxes,rank,state,input,residual,skip,weight,norm);
 return cudaGetLastError();
}
extern "C" int exchange(Mail** boxes,int rank,int*state,bf*input,bf*output,int n,int mode,cudaStream_t st){
 if(mode==0 && (n==40960 || n==5120)){
    decode_sum<256><<<20,n/160,0,st>>>(boxes,rank,state,reinterpret_cast<uint4*>(input),reinterpret_cast<uint4*>(output));
    return cudaGetLastError();
 }
 rendezvous<<<1,8,0,st>>>(boxes,rank,state,input,output);
 if(mode==0 && n>=327680 && n%16==0)
   scatter_sum<<<(n/16+255)/256,256,0,st>>>(boxes,rank,n/16);
 else collective<<<(n+255)/256,256,0,st>>>(boxes,rank,output,n,mode);
 rendezvous<<<1,8,0,st>>>(boxes,rank,state,nullptr,nullptr);
 return cudaGetLastError();
}


#include "head.cuh"

namespace boundary {
__global__ void rms8(const uint4* x,const float* weight,bf* norm){
    int lane=threadIdx.x, i=blockIdx.x*640+lane;
    uint4 v=x[i];
    __shared__ uint4 tile[640];
    tile[lane]=v;
    __shared__ float red[64];
    float4 w0=reinterpret_cast<const float4*>(weight)[2*lane];
    float4 w1=reinterpret_cast<const float4*>(weight)[2*lane+1];
    __syncthreads();
    float inv=rms_chains::factor<256,0,20>(reinterpret_cast<const bf*>(tile),red);
    #pragma unroll
    for(int k=0;k<4;k++){
        bf* a=reinterpret_cast<bf*>(&v);
        a[k]=__float2bfloat16(float(a[k])*inv*reinterpret_cast<float*>(&w0)[k]);
        a[4+k]=__float2bfloat16(float(a[4+k])*inv*reinterpret_cast<float*>(&w1)[k]);
    }
    reinterpret_cast<uint4*>(norm)[i]=v;
}
}
extern "C" int norm8(const uint4* x,const float* weight,bf* y,cudaStream_t st){
    boundary::rms8<<<8,640,0,st>>>(x,weight,y);
    return cudaGetLastError();
}
extern "C" int last8(Mail** boxes,int rank,int* state,const uint4* down,const uint4* skip,uint4* out,cudaStream_t st){
    pair_ring::reduce_row<false><<<8,640,0,st>>>(boxes,rank,state,down,out,skip,nullptr,nullptr);
    return cudaGetLastError();
}
namespace ship8 {
__device__ __forceinline__ Packet address(void* mail,int rank,int col,int r,void* self){
    using namespace pair_ring;
    Mail** boxes=static_cast<Mail**>(mail);
    int owner=col/640;
    Mail* base=self?static_cast<Mail*>(self):boxes[rank];
    Mail* peer=boxes[owner];
    unsigned first=row(base,r)->seq+1,second=first;
    int p=(col%640)/2;
    U64* lo=Route::cell(peer,r,int(first&1),rank,p);
    U64* hi=Route::cell(peer,r+1,int(second&1),rank,p);
    return {lo,hi,first,second};
}
__device__ __forceinline__ void publish(Packet p,unsigned x,unsigned y){
    pair_ring::send(p.p0,x,p.s0);
    pair_ring::send(p.p1,y,p.s1);
}
}

extern "C" int exchange_local(Mail** boxes,Mail* self,int rank,int* state,
                           uint4* x,uint4* skip,float* weight,uint4* residual,bf* norm,cudaStream_t st){
    // Entry selection occurs at graph capture. The graph contains just one kernel.
    switch(rank){
    case 0: pair_ring::reduce_row<true,0><<<8,640,0,st>>>(boxes,rank,state,x,residual,skip,weight,norm,self); break;
    case 1: pair_ring::reduce_row<true,1><<<8,640,0,st>>>(boxes,rank,state,x,residual,skip,weight,norm,self); break;
    case 2: pair_ring::reduce_row<true,2><<<8,640,0,st>>>(boxes,rank,state,x,residual,skip,weight,norm,self); break;
    case 3: pair_ring::reduce_row<true,3><<<8,640,0,st>>>(boxes,rank,state,x,residual,skip,weight,norm,self); break;
    case 4: pair_ring::reduce_row<true,4><<<8,640,0,st>>>(boxes,rank,state,x,residual,skip,weight,norm,self); break;
    case 5: pair_ring::reduce_row<true,5><<<8,640,0,st>>>(boxes,rank,state,x,residual,skip,weight,norm,self); break;
    case 6: pair_ring::reduce_row<true,6><<<8,640,0,st>>>(boxes,rank,state,x,residual,skip,weight,norm,self); break;
    case 7: pair_ring::reduce_row<true,7><<<8,640,0,st>>>(boxes,rank,state,x,residual,skip,weight,norm,self); break;
    default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
