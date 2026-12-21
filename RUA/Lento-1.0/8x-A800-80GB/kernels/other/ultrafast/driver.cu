// Copyright 2026 The RUAInfer Authors.
// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include "handoff.cuh"
#include "submit.cuh"
using bf = __nv_bfloat16;
#include "fused.cuh"
using U64=unsigned long long;
__device__ inline U64 now(){U64 v;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(v));return v;}

// Input words 0..4 are length cap, point mode, prompt length and two EOS ids.
// Output words 5..12 carry count, next KV position, done, error, launches,
// next graph width, accepted draft count and proposed draft count.
__global__ void reset(int* s) {
  for(int i=5;i<29;i++)s[i]=0;
  s[6]=s[2];
  ((U64*)s)[7]=now();
}
// Timestamps are local to a rank. Measure only prefill phases here.
__global__ void record_phase(int* s,int slot){
  s[slot]=(now()-((U64*)s)[7])/1000;
}
extern "C" int phase(int* s,int slot,cudaStream_t stream){
  record_phase<<<1,1,0,stream>>>(s,slot);
  return cudaGetLastError();
}
__device__ bool digit(int i){return i>=15 && i<25;}
__global__ void step(int *s, const long long *pred, int width, int *out,
                     cudaGraphExec_t *graphs,const unsigned char* stops,int capacity) {
  int count=s[5], before=count;
  if(s[8]){out[8]=s[8];return;}
  int* next=s+16;
  s[12]+=width-1;
  for(int j=0;j<width;j++){
    int token=pred[j];
    bool accept=s[30]!=2 && j+1<width && next[j+1]==token;
    if(accept) s[11]++;
    s[32+count]=token;
    ((U64*)(s+32+capacity))[count]=now()-((U64*)s)[7];
    count++;
    s[5]=count;
    s[6]=s[2]+count-1;
    next[0]=token;
    if(count>=s[0]||token==s[3]||token==s[4]||(s[1]&&stops[token])){
      s[7]=1;
      break;
    }
    if(!accept)break;
  }
  // An accepted draft advances one more input state. The bonus (or first
  // disagreement) becomes the next anchor and has not yet entered the model.
  s[26]=width==8 ? count-before : 0;
  if(!s[7]){
    int w=s[30] ? 8 : 1;
    if(s[1]){
      int* t=s+32+count;
      if(t[-1]==27){
        const int header[7]={7706,23897,428,16,220,16,220};
        for(int j=0;j<7;j++) next[j+1]=header[j];
        w=8;
      }else if(count>=4 && t[-4]==220 && digit(t[-3])&&digit(t[-2])&&digit(t[-1])){
        next[1]=(count>=5 && t[-5]==16)?220:755;
        w=2;
      }
    }
    if(!s[30] && count+w>s[0])w=1;
    s[10]=w;
    if(s[29]){out[10]=w;return;} // host-driven reference
    s[9]++;
    s[8]=(int)cudaGraphLaunch(graphs[w],cudaStreamGraphTailLaunch);
    if(!s[8])return;
  }
  // Only rank six has a continuation graph. It starts Molmo without
  // making the CPU decode a string, launch a graph, or inspect tokens.
  if(s[7] && s[31]==1 && graphs[0]){
    s[8]=(int)cudaGraphLaunch(graphs[0],cudaStreamGraphTailLaunch);
  }
  if(s[7] && s[31]==2 && !project_action(s,out,reinterpret_cast<const double*>(graphs[0])))s[8]=-206;
  // Only publish tokens to the mapped host buffer at completion.
  for(int i=0;i<13;i++)out[i]=s[i];
  // Return the reset timestamp in the unused header, with no extra event or wait.
  ((U64*)out)[7]=((U64*)s)[7];
  if(s[31]!=2){out[24]=s[24];out[25]=s[25];} // linked XYZ occupies words 16..27
  for(int i=0;i<count;i++){
    out[32+i]=s[32+i];
    ((U64*)(out+32+capacity))[i]=((U64*)(s+32+capacity))[i];
  }
}
extern "C" int init_request(int*s,cudaStream_t stream){
  reset<<<1,1,0,stream>>>(s);
  return cudaGetLastError();
}
extern "C" int advance(int*s,long long*pred,int width,int*out,cudaGraphExec_t*graphs,
                        unsigned char*stops,int capacity,cudaStream_t stream){
  step<<<1,1,0,stream>>>(s,pred,width,out,graphs,stops,capacity);
  return cudaGetLastError();
}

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
 if constexpr(Width==640){
    // The all-reduce produces BF16. Normalize the unrounded residual
    // sum, exactly as in the standalone Qwen residual_norm path.
    uint4 residual=skip[i];
    __shared__ float tile[5120];
    #pragma unroll
    for(int k=0;k<8;k++){
        float a=float(reinterpret_cast<bf*>(&v)[k])+float(reinterpret_cast<bf*>(&residual)[k]);
        tile[lane*8+k]=a;
        reinterpret_cast<bf*>(&v)[k]=__float2bfloat16(a);
    }
    out[i]=v;
    lento_ops::finish_norm<5120,64,640>(tile,weight,norm,blockIdx.x*5120);
 }else out[i]=v;
}
extern "C" int exchange_norm(Mail** boxes,int rank,int*state,uint4*input,uint4*skip,
                             float*weight,uint4*residual,bf*norm,cudaStream_t st){
 decode_sum<640><<<8,640,0,st>>>(boxes,rank,state,input,residual,skip,weight,norm);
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

// A warp owns a single value column of a 128 by 128 recurrent Gated DeltaNet
// state. Keep its four elements per lane in registers for the whole prompt.
__device__ float sumwarp(float x){
 #pragma unroll
 for(int k=16;k;k>>=1)x+=__shfl_xor_sync(0xffffffff,x,k);
 return x;
}
#include "prefill.cuh"
template<bool Cached>
__global__ void recurrent(const float* inv,const bf* x,const float* decay,const float* beta,float* state,bf* out,int length,bool prefill,const int* control){
 const int h=blockIdx.y, lane=threadIdx.x, col=blockIdx.x*blockDim.y+threadIdx.y;
 float* mem=state+(h*128+col)*128+4*lane;
 // The head/column strip belongs to one warp. It reads its committed state
 // before overwriting any speculative slot. Slot zero holds the prefill.
 constexpr int stride=6*128*128;
 int slot=control?control[26]:0;
 float4 m=prefill?make_float4(0,0,0,0):*reinterpret_cast<float4*>(mem+slot*stride);
 #pragma unroll 4
 for(int t=0;t<length;t++){
   const bf* p=x+t*1280+(h/3)*128+4*lane;
   float q[4],k[4],normq=0,normk=0,kv=0;
   float decay_t=decay[t*6+h];
   float* a=(float*)&m;
   #pragma unroll
   for(int j=0;j<4;j++){
     a[j]*=decay_t;
     k[j]=__bfloat162float(p[256+j]);
     q[j]=__bfloat162float(p[j]);
     normq+=q[j]*q[j];normk+=k[j]*k[j];
     kv+=a[j]*k[j];
   }
   float kn=Cached?inv[4*t+2+h/3]:rsqrtf(sumwarp(normk)+1.e-6f);
   float qn=Cached?inv[4*t+h/3]:rsqrtf(sumwarp(normq)+1.e-6f);
   float v=__bfloat162float(x[t*1280+512+h*128+col]);
   float d=(v-sumwarp(kv)*kn)*beta[t*6+h]*kn;
   float o=0;
   #pragma unroll
   for(int j=0;j<4;j++){a[j]+=k[j]*d;o+=a[j]*q[j];}
   o=sumwarp(o)*qn*0.08838834764831845f;
   if(control)*reinterpret_cast<float4*>(mem+(t+1)*stride)=m;
   if(!lane)out[(t*6+h)*128+col]=__float2bfloat16(o);
 }
 if(!control)*reinterpret_cast<float4*>(mem)=m;
}
extern "C" int scan_delta_fp32(float* inv,bf* x,float* decay,float* beta,float* state,bf* out,int n,int prefill,cudaStream_t st){
 recurrent<true><<<dim3(64,6),dim3(32,2),0,st>>>(inv,x,decay,beta,state,out,n,prefill,nullptr);
 return cudaGetLastError();
}
extern "C" int verify_delta_fp32(bf*x,float*decay,float*beta,float*state,bf*out,int*control,cudaStream_t st){
 recurrent<false><<<dim3(64,6),dim3(32,2),0,st>>>(nullptr,x,decay,beta,state,out,8,false,control);
 return cudaGetLastError();
}

// Resolve the seven top-16 candidate sets in predecessor order on the GPU.
__global__ void walk_path(const float* scores,const long long* ids,int* control){
 int parent=0;
 for(int t=0;t<7;t++){
   const float *row=scores+16*(t*16+parent);
   int best=0;
   for(int j=1;j<16;j++) if(row[j]>row[best]) best=j;
   control[17+t]=ids[16*t+best];
   parent=best;
 }
}
extern "C" int walk(float* scores,long long* ids,int* control,cudaStream_t st){
 walk_path<<<1,1,0,st>>>(scores,ids,control);
 return cudaGetLastError();
}

// One thread owns a channel for all eight candidate positions. Read the
// committed window once before overwriting any rollback slot. The packed
// projection is QKV[1280], output gate[768], beta[6], decay[6].
__global__ void prepare_gdn(const bf* x,const float* kernel,const float* A,
 const float* bias,bf* history,const int* s,bf* mixed,float* decay,float* beta){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 const bf* anchor=history+s[26]*3840+i;
 bf a=anchor[0], b=anchor[1280], c=anchor[2560];
 float4 w=reinterpret_cast<const float4*>(kernel)[i];
 #pragma unroll
 for(int t=0;t<8;t++){
    bf d=x[t*2060+i];
    float v=conv_product(float(a),w.x)+conv_product(float(b),w.y);
    v+=conv_product(float(c),w.z);
    v+=conv_product(float(d),w.w);
    mixed[t*1280+i]=__float2bfloat16(v/(1.f+expf(-v)));
    bf* next=history+(t+1)*3840+i;
    next[0]=b;next[1280]=c;next[2560]=d;
    a=b;b=c;c=d;
 }
 if(i<48){
    int h=i%6,offset=(i/6)*2060+2048+h;
    beta[i]=1.f/(1.f+expf(-float(x[offset])));
    float z=float(x[offset+6])+bias[h];
    decay[i]=expf(A[h]*(z>20.f?z:log1pf(expf(z))));
 }
}
extern "C" int prepare_verify_fp32(bf* x,float* kernel,float* A,float* bias,bf* history,
 int* s,bf* mixed,float* decay,float* beta,cudaStream_t st){
 prepare_gdn<<<20,64,0,st>>>(x,kernel,A,bias,history,s,mixed,decay,beta);
 return cudaGetLastError();
}
