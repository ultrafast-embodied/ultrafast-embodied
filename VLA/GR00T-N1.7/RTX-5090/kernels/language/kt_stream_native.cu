#include <cuda.h>
#include <map>
// Full ordinary text Transformer Block, one cooperative 170-CTA kernel.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_pipeline_primitives.h>
#include <cooperative_groups.h>
#include <stdint.h>
#include <cuda/atomic>
#include <math.h>
namespace cg=cooperative_groups;
__device__ int part_index(int r,int c){return r*64+(c^((r&1)|((r&6)<<2)));}
__device__ void sync256(){asm volatile("bar.sync 15,256;":::"memory");}
#define BLOCK_M 32
#define STAGES 4
#ifndef PIPE_K
#define PIPE_K 64
#endif
constexpr int PM=160;
struct Args{
 const half *x,*n1w,*n2w,*qn,*kn;
 const uint8_t *qw;const float *qas,*qws;
 const uint8_t *ow;const float *oas,*ows;
 const uint8_t *uw;const float *uas,*gws,*uws;
 const uint8_t *dw;const float *das,*dws;
 const half *cos,*sin;
 uint8_t *xq;half *raw;__nv_bfloat16 *q,*k,*v;uint8_t *aq;half *residual,*gu;uint8_t *uq;half *out;
 const half*deep;const int*map;
 int m;float eps,heps;uint64_t*timing;unsigned*ready;unsigned epoch;
};
__device__ void wait_ready(unsigned*p,unsigned n){
 cuda::atomic_ref<unsigned,cuda::thread_scope_device> v(*p);while(v.load(cuda::memory_order_acquire)<n)__nanosleep(32);
}
__device__ void publish(unsigned*p){
 sync256();if(!threadIdx.x){cuda::atomic_ref<unsigned,cuda::thread_scope_device> v(*p);v.fetch_add(1,cuda::memory_order_release);}sync256();
}
__device__ void publish_fast(unsigned*p){
 sync256();if(!threadIdx.x){asm volatile("red.release.gpu.global.add.u32 [%0], 1;"::"l"(p):"memory");}
}
__device__ float hf(float x){return __half2float(__float2half_rn(x));}
__device__ __forceinline__ float exact_fast_silu(float x){
 unsigned bits=__half_as_ushort(__float2half_rn(x));
 if((bits&0x7c00)==0x7c00)return hf(__fdiv_rn(x,1.f+expf(-x)));
 if(bits==49523)return __half2float(__ushort_as_half(45405));
 return hf(__fdividef(x,1.f+expf(-x)));
}
__device__ __forceinline__ uint8_t enc(float x,float s){return __nv_fp8_e4m3(fminf(448.f,fmaxf(-448.f,__fmul_rn(x,__fdividef(1.f,s))))).__x;}

__device__ __forceinline__ uint16_t enc2(float x,float y,float inv){
 float2 v={fminf(448.f,fmaxf(-448.f,__fmul_rn(x,inv))),fminf(448.f,fmaxf(-448.f,__fmul_rn(y,inv)))};
 return __nv_cvt_float2_to_fp8x2(v,__NV_SATFINITE,__NV_E4M3);
}

__device__ float rsq(float x){float y;asm("rsqrt.approx.ftz.f32 %0,%1;":"=f"(y):"f"(x));return y;}
__device__ float reduce256(float v,float* sm){
 int lane=threadIdx.x%32,warp=threadIdx.x/32;
 #pragma unroll
 for(int d=16;d;d>>=1)v=__fadd_rn(v,__shfl_xor_sync(0xffffffff,v,d));
 if(!lane)sm[warp]=v;sync256();
 if(!warp){v=lane<8?sm[lane]:0.f;
  #pragma unroll
  for(int d=4;d;d>>=1)v=__fadd_rn(v,__shfl_xor_sync(0xffffffff,v,d));
  if(!lane)sm[0]=v;
 }
 sync256();return sm[0];
}
__device__ void mma8(float*d,uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,uint32_t b0,uint32_t b1){
 asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
 :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
}
__device__ void mma16(float*d,uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,uint32_t b0,uint32_t b1){
 asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
 :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
}
__device__ uint32_t u32(const void*p){return *(const uint32_t*)p;}
#ifndef PIPE_K
#define PIPE_K 64
#endif
__device__ int swizzle(int row,int k){return row*PIPE_K+(k^(((row>>(PIPE_K==32?2:PIPE_K==64?1:0))&(PIPE_K/16-1))*16));}

struct alignas(16) Pipe{uint8_t a[BLOCK_M*2048],b[STAGES][64*PIPE_K],b2[STAGES][64*PIPE_K];};
__device__ int asw(int r,int k){return r*2048+(k^((r&7)*16));}
__device__ void weight(Pipe&p,int slot,const uint8_t*w,int col,int K,int kt,bool dual){
 int lane=threadIdx.x%32,warp=threadIdx.x/32;
 for(int i=lane;i<8*(PIPE_K/16);i+=32){int r=warp*8+i/(PIPE_K/16),k=i%(PIPE_K/16)*16;
  __pipeline_memcpy_async(p.b[slot]+swizzle(r,k),w+(col+r)*K+kt*PIPE_K+k,16);
  if(dual)__pipeline_memcpy_async(p.b2[slot]+swizzle(r,k),w+(6144+col+r)*K+kt*PIPE_K+k,16);
 }
 __pipeline_commit();
}
// Match the actual Triton norm_input reduction: 128 threads, 16 adjacent
// channels per thread, sequential local sum, then XOR 16..1 and 2..1.
struct Rw {uint4 w[2];};
__device__ __forceinline__ Rw pre_norm(const half*w){
 Rw v={};
 if(threadIdx.x<128&&w){
  #pragma unroll
  for(int i=0;i<2;i++)
   asm volatile("ld.global.v4.u32 {%0,%1,%2,%3},[%4];":"=r"(v.w[i].x),"=r"(v.w[i].y),"=r"(v.w[i].z),"=r"(v.w[i].w):"l"(w+threadIdx.x*16+i*8):"memory");
 }
 return v;
}
__device__ void rms(Args a,bool second,float*sm,Rw ps={}){
 const half*x=second?a.residual:a.x,*w=second?a.n2w:a.n1w;
 uint8_t*out=second?a.aq:a.xq;float scale=*(second?a.uas:a.qas);
 for(int row=blockIdx.x;row<PM;row+=gridDim.x){
  if(!second && !w){publish_fast(a.ready+372+row/32);continue;}
  if(second && !threadIdx.x)wait_ready(a.ready+357+row/32,a.epoch*32);
  sync256();
  float vals[16],sum=0.f;
  int lane=threadIdx.x%32,warp=threadIdx.x/32;
  if(threadIdx.x<128){
   uint4 in4[2]={{0,0,0,0},{0,0,0,0}};
   if(row<a.m){in4[0]=((const uint4*)(x+row*2048+threadIdx.x*16))[0];in4[1]=((const uint4*)(x+row*2048+threadIdx.x*16))[1];}
   const half* inhalf=(const half*)in4;
   #pragma unroll
   for(int i=0;i<16;i++)vals[i]=__half2float(inhalf[i]);
   sum=__fmul_rn(vals[0],vals[0]);
   #pragma unroll
   for(int i=1;i<16;i++)sum=__fadd_rn(__fmul_rn(vals[i],vals[i]),sum);
   #pragma unroll
   for(int d=16;d;d>>=1)sum=__fadd_rn(sum,__shfl_xor_sync(0xffffffff,sum,d));
   if(!lane)sm[warp]=sum;
  }
  sync256();
  float4 q4=*reinterpret_cast<float4*>(sm);
  sum=__fadd_rn(__fadd_rn(q4.x,q4.z),__fadd_rn(q4.y,q4.w));
  float inv=rsq(__fadd_rn(sum/2048.f,a.eps));
  if(threadIdx.x<128){
   uint4 weights[2]={((const uint4*)(w+threadIdx.x*16))[0],((const uint4*)(w+threadIdx.x*16))[1]};
   const half* whalf=(const half*)ps.w;
   uint4 packed={0,0,0,0};uint32_t* words=(uint32_t*)&packed;
   #pragma unroll
   for(int i=0;i<16;i+=2){half2 u=__floats2half2_rn(vals[i]*inv,vals[i+1]*inv);half2 v=__hmul2(u,*(const half2*)(whalf+i));float x=__half2float(v.x),y=__half2float(v.y);words[i/4]|=uint32_t(enc2(x,y,__fdividef(1.f,scale)))<<((i%4)*8);}
   int c=threadIdx.x*16;
   *(uint4*)(out+(second?row*2048+c:(row/32*32+c/64)*2048+swizzle(row%32,c%64)))=packed;
  }
  asm volatile("fence.proxy.async.global;":::"memory");
  publish_fast(a.ready+(second?362:372)+row/32);
 }
}
template<int MODE>__device__ void gemm(Args a,unsigned char* memory){
 // MODE: 0 QKV, 1 O+residual, 2 Up+GELU+quant, 3 Down+residual.
 constexpr int K=MODE==3?6144:2048,N=MODE==0?4096:MODE==2?6144:2048,SPLITS=MODE==2?1:4;
 const uint8_t*x=MODE==0?a.xq:MODE==3?a.uq:a.aq,*w=MODE==0?a.qw:MODE==1?a.ow:MODE==2?a.uw:a.dw;
 Pipe&p=*(Pipe*)memory;half*tile=(half*)(memory+sizeof(Pipe));
 int lane=threadIdx.x%32,warp=threadIdx.x/32,g=lane/4,t=lane%4;

 constexpr int ROWS=PM/BLOCK_M;int group=blockIdx.x%ROWS;
 int first=group*(N/64)+blockIdx.x/ROWS;
 int last=(group+1)*(N/64);
 int stride=gridDim.x/ROWS+(group<gridDim.x%ROWS);bool cached=false;
 for(int task=first;task<last;task+=stride){
  int row=task/(N/64)*BLOCK_M,col=task%(N/64)*64;
  if constexpr(MODE!=3){if(!threadIdx.x)wait_ready(a.ready+(MODE==0?372:MODE==1?352:362)+row/32,a.epoch*32);sync256();}
  float sum[BLOCK_M/16][4]={},sumu[BLOCK_M/16][4]={};
  #pragma unroll
  for(int s=0;s<SPLITS;s++){
   int begin=s*(K/PIPE_K/SPLITS),end=begin+K/PIPE_K/SPLITS;float d[BLOCK_M/16][4]={},du[BLOCK_M/16][4]={};
   if constexpr(MODE==3){for(int slot=0;slot<STAGES;slot++)weight(p,slot,w,col,K,begin+slot,false);}
   if constexpr(MODE==3){if(!threadIdx.x)wait_ready(a.ready+380+row/32*4+s,a.epoch*16);sync256();}

   if(MODE==3||!cached){
    constexpr int AK=MODE==3?1536:2048;
    for(int i=threadIdx.x;i<BLOCK_M*(AK/16);i+=256){int r=i/(AK/16),k=i%(AK/16)*16;
     __pipeline_memcpy_async(p.a+asw(r,k),x+(row+r)*K+(MODE==3?s*1536:0)+k,16);
    }
    __pipeline_commit();__pipeline_wait_prior(0);sync256();cached=true;
   }
   #pragma unroll
   for(int slot=0;slot<STAGES;slot++)if constexpr(MODE!=3)weight(p,slot,w,col,K,begin+slot,MODE==2);
   for(int kt=begin;kt<end;kt++){
    if(kt+STAGES<=end)__pipeline_wait_prior(STAGES-1);else __pipeline_wait_prior(0);
    __syncwarp();int slot=(kt-begin)%STAGES;
    #pragma unroll
    for(int kk=0;kk<PIPE_K;kk+=32){
     uint32_t b0,b1;unsigned br=warp*8+lane%8,bc=kk+((lane/8)%2)*16,ba=__cvta_generic_to_shared(p.b[slot]+swizzle(br,bc));
     asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];":"=r"(b0),"=r"(b1):"r"(ba));
     uint32_t u0=0,u1=0;
     if constexpr(MODE==2){unsigned ua=__cvta_generic_to_shared(p.b2[slot]+swizzle(br,bc));
      asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];":"=r"(u0),"=r"(u1):"r"(ua));}
     #pragma unroll
     for(int rr=0;rr<BLOCK_M/16;rr++){
      unsigned ar=rr*16+lane%16,ac=(MODE==3?kt-begin:kt)*PIPE_K+kk+(lane/16)*16,aa=__cvta_generic_to_shared(p.a+asw(ar,ac));uint32_t a0,a1,a2,a3;
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(a0),"=r"(a1),"=r"(a2),"=r"(a3):"r"(aa));
      mma8(d[rr],a0,a1,a2,a3,b0,b1);
      if constexpr(MODE==2)mma8(du[rr],a0,a1,a2,a3,u0,u1);

     }
    }
    __syncwarp();if(kt+STAGES<end)weight(p,slot,w,col,K,kt+STAGES,MODE==2);
   }
   sync256();
   #pragma unroll
   for(int rr=0;rr<BLOCK_M/16;rr++)for(int i=0;i<4;i++){sum[rr][i]=__fadd_rn(sum[rr][i],d[rr][i]);if constexpr(MODE==2)sumu[rr][i]=__fadd_rn(sumu[rr][i],du[rr][i]);}
  }
  #pragma unroll
  for(int rr=0;rr<BLOCK_M/16;rr++)for(int i=0;i<4;i++){
   int r=row+rr*16+g+(i/2)*8,c=col+warp*8+t*2+i%2;
   float scale=*(MODE==0?a.qas:MODE==1?a.oas:MODE==2?a.uas:a.das)*(*(MODE==0?a.qws:MODE==1?a.ows:MODE==2?(c<6144?a.gws:a.uws):a.dws));
   float z=hf(sum[rr][i]*scale);
   if constexpr(MODE==0)a.raw[r*4096+c]=__float2half_rn(z);
   if constexpr(MODE==1){if(r<a.m)a.residual[r*2048+c]=__float2half_rn(z+__half2float(a.x[r*2048+c]));}
   if constexpr(MODE==2){float u=hf(sumu[rr][i]*(*a.uas * *a.uws));float v=hf(__fdiv_rn(z,1.f+expf(-z)));a.uq[r*6144+c]=enc(hf(v*u),*a.das);}
   if constexpr(MODE==3){if(r<a.m){z=hf(z+__half2float(a.residual[r*2048+c]));if(a.deep && a.map[r]>=0)z+=__half2float(a.deep[a.map[r]*2048+c]);a.out[r*2048+c]=__float2half_rn(z);}}
  }
  sync256();
  if constexpr(MODE==0)publish(a.ready+row/32*32+col/128);
  if constexpr(MODE==1)publish(a.ready+357+row/32);
  if constexpr(MODE==2)publish(a.ready+380+row/32*4+col/1536);
 }
}

// Four 64-thread groups compute the four original K partitions concurrently.
struct alignas(16) DownPipe{uint8_t a[4][2][32*64],b[4][2][64*64];};
__device__ void down_load(DownPipe&p,int group,int slot,Args a,int row,int col,int kt){
 int tid=threadIdx.x%64;
 for(int i=tid;i<32*4;i+=64){int r=i/4,k=i%4*16;
  __pipeline_memcpy_async(p.a[group][slot]+swizzle(r,k),a.uq+(row+r)*6144+group*1536+kt*64+k,16);}
 for(int i=tid;i<64*4;i+=64){int r=i/4,k=i%4*16;
  __pipeline_memcpy_async(p.b[group][slot]+swizzle(r,k),a.dw+(col+r)*6144+group*1536+kt*64+k,16);}
 __pipeline_commit();
}
__device__ void parallel_down(Args a,unsigned char*memory){
 int rowgroup=blockIdx.x%5,ordinal=blockIdx.x/5;if(ordinal>=32)return;
 int row=rowgroup*32,col=ordinal*64,group=threadIdx.x/64,lane=threadIdx.x%32,warp=threadIdx.x/32%2,g=lane/4,t=lane%4;
 auto&p=*(DownPipe*)memory;
 if(threadIdx.x%64==0)wait_ready(a.ready+380+rowgroup*4+group,a.epoch*16);
 asm volatile("bar.sync %0, 64;"::"r"(1+group):"memory");
 down_load(p,group,0,a,row,col,0);down_load(p,group,1,a,row,col,1);
 float d[2][4][4]={};
 for(int kt=0;kt<24;kt++){
  if(kt+2<=24)__pipeline_wait_prior(1);else __pipeline_wait_prior(0);
  asm volatile("bar.sync %0, 64;"::"r"(1+group):"memory");int slot=kt%2;
  #pragma unroll
  for(int kk=0;kk<64;kk+=32){
   uint32_t bs[4][2];
   #pragma unroll
   for(int n=0;n<4;n++){
    unsigned br=warp*32+n*8+lane%8,bc=kk+lane/8%2*16,ba=__cvta_generic_to_shared(p.b[group][slot]+swizzle(br,bc));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];":"=r"(bs[n][0]),"=r"(bs[n][1]):"r"(ba));}
   #pragma unroll
   for(int rr=0;rr<2;rr++){
    unsigned ar=rr*16+lane%16,ac=kk+lane/16*16,aa=__cvta_generic_to_shared(p.a[group][slot]+swizzle(ar,ac));uint32_t x0,x1,x2,x3;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(x0),"=r"(x1),"=r"(x2),"=r"(x3):"r"(aa));
    #pragma unroll
    for(int n=0;n<4;n++)mma8(d[rr][n],x0,x1,x2,x3,bs[n][0],bs[n][1]);}
  }
  asm volatile("bar.sync %0, 64;"::"r"(1+group):"memory");
  if(kt+2<24)down_load(p,group,slot,a,row,col,kt+2);
 }
 sync256();float*partial=(float*)memory;
 #pragma unroll
 for(int rr=0;rr<2;rr++)for(int n=0;n<4;n++)for(int i=0;i<4;i++){
  int r=rr*16+g+i/2*8,c=warp*32+n*8+t*2+i%2;partial[group*2048+part_index(r,c)]=d[rr][n][i];}
 sync256();float scale=*a.das * *a.dws;
 for(int i=threadIdx.x;i<2048;i+=256){float sum=0;
  #pragma unroll
  for(int split=0;split<4;split++)sum=__fadd_rn(sum,partial[split*2048+part_index(i/64,i%64)]);
  int r=row+i/64,c=col+i%64;if(r<a.m){float z=hf(sum*scale);z=hf(z+__half2float(a.residual[r*2048+c]));
   if(a.deep&&a.map[r]>=0)z+=__half2float(a.deep[a.map[r]*2048+c]);a.out[r*2048+c]=__float2half_rn(z);}
 }
}

struct alignas(16) OPipe{uint8_t a[4][4][32*64],b[4][4][64*64];};
__device__ void o_load(OPipe&p,int group,int slot,Args a,int row,int col,int kt){
 int tid=threadIdx.x%64;
 for(int i=tid;i<32*4;i+=64){int r=i/4,k=i%4*16;
  __pipeline_memcpy_async(p.a[group][slot]+i*16,a.aq+(row/32*32+group*8+kt)*2048+r*64+k,16);}
 for(int i=tid;i<64*4;i+=64){int r=i/4,k=i%4*16;
  __pipeline_memcpy_async(p.b[group][slot]+i*16,a.ow+(col/64*32+group*8+kt)*4096+i*16,16);}
 __pipeline_commit();
}
__device__ void o_activation(OPipe&p,int group,int slot,Args a,int row,int col,int kt){
 int tid=threadIdx.x%64;
 for(int i=tid;i<32*4;i+=64){int r=i/4,k=i%4*16;
  __pipeline_memcpy_async(p.a[group][slot]+i*16,a.aq+(row/32*32+group*8+kt)*2048+r*64+k,16);}
 __pipeline_commit();
}
__device__ void o_weight(OPipe&p,int group,int slot,Args a,int row,int col,int kt){
 int tid=threadIdx.x%64;
 for(int i=tid;i<64*4;i+=64){int r=i/4,k=i%4*16;
  __pipeline_memcpy_async(p.b[group][slot]+i*16,a.ow+(col/64*32+group*8+kt)*4096+i*16,16);}
 __pipeline_commit();
}
__device__ void parallel_o(Args a,unsigned char*memory){
 int rowgroup=blockIdx.x/32,ordinal=blockIdx.x%32;if(blockIdx.x>=160)return;
 int row=rowgroup*32,col=ordinal*64,group=threadIdx.x/64,lane=threadIdx.x%32,warp=threadIdx.x/32%2,g=lane/4,t=lane%4;
 auto&p=*(OPipe*)memory;
 o_weight(p,group,0,a,row,col,0);o_weight(p,group,1,a,row,col,1);
 float scale=*a.oas * *a.ows;
 uint2 earlyres[2];
 #pragma unroll
 for(int step=0;step<2;step++){
  int ii=threadIdx.x*4+step*1024,r=row+ii/64,c=col+ii%64;
  if(r<a.m)earlyres[step]=*(const uint2*)(a.x+r*2048+c);
 }
 if(threadIdx.x%64==0)wait_ready(a.ready+352+rowgroup,a.epoch*32);
 asm volatile("bar.sync %0, 64;"::"r"(1+group):"memory");
 o_activation(p,group,0,a,row,col,0);o_activation(p,group,1,a,row,col,1);
 float d[2][4][4]={};
 #pragma unroll 4
 for(int kt=0;kt<8;kt++){
  if(kt+2<=8)__pipeline_wait_prior(1);else __pipeline_wait_prior(0);
  asm volatile("bar.sync %0, 64;"::"r"(1+group):"memory");int slot=kt%4;
  #pragma unroll
  for(int kk=0;kk<64;kk+=32){
   uint32_t bs[4][2];
   #pragma unroll
   for(int n=0;n<4;n+=2){
     unsigned br=warp*32+(n+lane/16)*8+lane%8,bc=kk+lane/8%2*16,ba=__cvta_generic_to_shared(p.b[group][slot]+swizzle(br,bc));
     asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(bs[n][0]),"=r"(bs[n][1]),"=r"(bs[n+1][0]),"=r"(bs[n+1][1]):"r"(ba));}
   #pragma unroll
   for(int rr=0;rr<2;rr++){
    unsigned ar=rr*16+lane%16,ac=kk+lane/16*16,aa=__cvta_generic_to_shared(p.a[group][slot]+swizzle(ar,ac));uint32_t x0,x1,x2,x3;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(x0),"=r"(x1),"=r"(x2),"=r"(x3):"r"(aa));
    #pragma unroll
    for(int n=0;n<4;n++)mma8(d[rr][n],x0,x1,x2,x3,bs[n][0],bs[n][1]);}
  }

  if(kt+2<8)o_load(p,group,(kt+2)%4,a,row,col,kt+2);
 }
 sync256();float*partial=(float*)memory;
 #pragma unroll
 for(int rr=0;rr<2;rr++)for(int n=0;n<4;n++)for(int i=0;i<4;i+=2){
  int r=rr*16+g+i/2*8,c=warp*32+n*8+t*2;
  float v0=d[rr][n][i],v1=d[rr][n][i+1];
  *reinterpret_cast<float2*>(partial+group*2048+(r*64+(c^((r&3)*8))))=make_float2(v0,v1);
 }
 sync256();
 for(int i=threadIdx.x*4;i<2048;i+=1024){
  int rr=i/64,cc=i%64,r=row+rr,c=col+cc;
  float sums[4]={0,0,0,0};
  #pragma unroll
  for(int split=0;split<4;split++){
   float4 four=*(const float4*)(partial+split*2048+(rr*64+(cc^((rr&3)*8))));
   float* p=(float*)&four;
   #pragma unroll
   for(int j=0;j<4;j++)sums[j]=__fadd_rn(sums[j],p[j]);
  }
  if(r<a.m){
   uint2 bits=earlyres[i/1024];const half2* h=(const half2*)&bits;uint2 packed;half2* out=(half2*)&packed;
   #pragma unroll
   for(int j=0;j<2;j++)out[j]=__hadd2(__floats2half2_rn(sums[j*2]*scale,sums[j*2+1]*scale),h[j]);
   *(uint2*)(a.residual+r*2048+c)=packed;
  }
 }
 publish_fast(a.ready+357+rowgroup);
}

__device__ void qkv_prepare(Args a){
 int lane=threadIdx.x%32,warp=threadIdx.x/32;
 if(blockIdx.x>=160)return;
 int group=blockIdx.x/32,head=blockIdx.x%32;
 if(!threadIdx.x)wait_ready(a.ready+group*32+head,a.epoch*2);sync256();
 for(int row=group*32+warp;row<(group+1)*32;row+=8){float v[4];
  #pragma unroll
  for(int i=0;i<4;i++)v[i]=row<a.m?__half2float(a.raw[row*4096+head*128+lane+i*32]):0.f;
  if(head<24){
   float sum=v[0]*v[0];
   #pragma unroll
   for(int i=1;i<4;i++)sum=__fadd_rn(sum,v[i]*v[i]);
   #pragma unroll
   for(int shift=1;shift<32;shift*=2)sum=__fadd_rn(sum,__shfl_sync(0xffffffff,sum,(lane+shift)%32));
   float inv=rsq(__shfl_sync(0xffffffff,sum,0)/128.f+a.heps);const half*w=head<16?a.qn:a.kn;
   #pragma unroll
   for(int i=0;i<4;i++)v[i]=hf(hf(v[i]*inv)*__half2float(w[lane+i*32]));
   __nv_bfloat16*dst=head<16?a.q:a.k;int h=head<16?head:head-16;
   #pragma unroll
   for(int i=0;i<4;i++){int c=lane+i*32;float other=v[(i+2)%4];if(i<2)other=-other;float z=0;
    if(row<a.m)z=hf(hf(v[i]*__half2float(a.cos[row*128+c]))+hf(other*__half2float(a.sin[row*128+c])));
    dst[(h*PM+row)*128+c]=__float2bfloat16_rn(z);
   }
  }else{
   #pragma unroll
   for(int i=0;i<4;i++)a.v[((head-24)*PM+row)*128+lane+i*32]=__float2bfloat16_rn(v[i]);
  }
 }
 publish(a.ready+160+group*32+head);publish(a.ready+320+head);
}
// A CTA owns a complete 128-channel head, so head normalization and RoPE
// consume shared projection results without a global raw-QKV handoff.
struct alignas(16) HeadPipe{uint8_t a[32*2048],b[2][128*64];};
__device__ void head_weight(HeadPipe&p,int slot,int kt,Args a,int head){
 int lane=threadIdx.x%32,warp=threadIdx.x/32;
 for(int i=lane;i<64;i+=32){int r=warp*16+i/4,k=i%4*16;
  __pipeline_memcpy_async(p.b[slot]+swizzle(r,k),a.qw+(head*128+r)*2048+kt*64+k,16);}
 __pipeline_commit();
}
__device__ void qkv_incta(Args a,unsigned char*memory){
 if(blockIdx.x>=160)return;
 int rowgroup=blockIdx.x/32,head=blockIdx.x%32,row=rowgroup*32;
 int lane=threadIdx.x%32,warp=threadIdx.x/32,g=lane/4,t=lane%4;auto&p=*(HeadPipe*)memory;
 if(!threadIdx.x)wait_ready(a.ready+372+rowgroup,a.epoch*32);sync256();
 for(int i=threadIdx.x;i<32*128;i+=256){int r=i/128,k=i%128*16;
  __pipeline_memcpy_async(p.a+asw(r,k),a.xq+(row+r)*2048+k,16);}
 __pipeline_commit();__pipeline_wait_prior(0);sync256();

 float sum[2][2][4]={};
 #pragma unroll
 for(int part=0;part<4;part++){
  float d[2][2][4]={};
  for(int chunk=0;chunk<8;chunk++){
   int kt=part*8+chunk,slot=kt%2;
   if(kt<31)__pipeline_wait_prior(1);else __pipeline_wait_prior(0);__syncwarp();
   #pragma unroll
   for(int kk=0;kk<64;kk+=32){uint32_t b0[2],b1[2];
    #pragma unroll
    for(int n=0;n<2;n++){
     unsigned br=warp*16+n*8+lane%8,bc=kk+lane/8%2*16,ba=__cvta_generic_to_shared(p.b[slot]+swizzle(br,bc));
     asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];":"=r"(b0[n]),"=r"(b1[n]):"r"(ba));}
    #pragma unroll
    for(int rr=0;rr<2;rr++){
     unsigned ar=rr*16+lane%16,ac=kt*64+kk+lane/16*16,aa=__cvta_generic_to_shared(p.a+asw(ar,ac));uint32_t a0,a1,a2,a3;
     asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(a0),"=r"(a1),"=r"(a2),"=r"(a3):"r"(aa));
     #pragma unroll
     for(int n=0;n<2;n++)mma8(d[rr][n],a0,a1,a2,a3,b0[n],b1[n]);}
   }
   __syncwarp();if(kt+2<32)head_weight(p,slot,kt+2,a,head);
  }
  #pragma unroll
  for(int rr=0;rr<2;rr++)for(int n=0;n<2;n++)for(int z=0;z<4;z++)sum[rr][n][z]=__fadd_rn(sum[rr][n][z],d[rr][n][z]);
 }
 sync256();half*tile=(half*)memory;float scale=*a.qas * *a.qws;
 #pragma unroll
 for(int rr=0;rr<2;rr++)for(int n=0;n<2;n++)for(int z=0;z<4;z++){
  int r=rr*16+g+z/2*8,c=warp*16+n*8+t*2+z%2;
  tile[r*128+(c^((r&7)*8))]=__float2half_rn(sum[rr][n][z]*scale);
 }
 sync256();
 for(int rr=warp;rr<32;rr+=8){int r=row+rr;float v[4];
  #pragma unroll
  for(int i=0;i<4;i++)v[i]=r<a.m?__half2float(tile[rr*128+((lane+i*32)^((rr&7)*8))]):0.f;
  if(head<24){float ss=v[0]*v[0];
   #pragma unroll
   for(int i=1;i<4;i++)ss=__fadd_rn(ss,v[i]*v[i]);
   #pragma unroll
   for(int shift=1;shift<32;shift*=2)ss=__fadd_rn(ss,__shfl_sync(0xffffffff,ss,(lane+shift)%32));
   float inv=rsq(__shfl_sync(0xffffffff,ss,0)/128.f+a.heps);const half*w=head<16?a.qn:a.kn;
   #pragma unroll
   for(int i=0;i<4;i++)v[i]=hf(hf(v[i]*inv)*__half2float(w[lane+i*32]));
   __nv_bfloat16*dst=head<16?a.q:a.k;int h=head<16?head:head-16;
   #pragma unroll
   for(int i=0;i<4;i++){int c=lane+i*32;float other=v[(i+2)%4];if(i<2)other=-other;float z=0;
    if(r<a.m)z=hf(hf(v[i]*__half2float(a.cos[r*128+c]))+hf(other*__half2float(a.sin[r*128+c])));
    dst[(h*PM+r)*128+c]=__float2bfloat16_rn(z);}
  }else{
   #pragma unroll
   for(int i=0;i<4;i++)a.v[((head-24)*PM+r)*128+lane+i*32]=__float2bfloat16_rn(v[i]);
  }
 }
 publish(a.ready+160+rowgroup*32+head);publish(a.ready+320+head);
}



__device__ unsigned smaddr(const void*p){return __cvta_generic_to_shared(p);}
__device__ void init_bar(uint64_t*p){asm volatile("mbarrier.init.shared.b64 [%0],1;"::"r"(smaddr(p)):"memory");}
__device__ void wait_bar(uint64_t*p,int phase){unsigned ok;do{asm volatile("{.reg .pred p; mbarrier.try_wait.parity.shared.b64 p,[%1],%2; selp.u32 %0,1,0,p;}":"=r"(ok):"r"(smaddr(p)),"r"(phase):"memory");}while(!ok);}
__device__ void wait_hint(uint64_t*p,int phase){unsigned ok;do{asm volatile("{.reg .pred p; mbarrier.try_wait.parity.shared.b64 p,[%1],%2,512; selp.u32 %0,1,0,p;}":"=r"(ok):"r"(smaddr(p)),"r"(phase):"memory");}while(!ok);}
__device__ void expect_bar(uint64_t*p){asm volatile("mbarrier.arrive.expect_tx.shared.b64 _,[%0],10240;"::"r"(smaddr(p)):"memory");}
__device__ void bulk(void*d,const void*s,uint64_t*bar,int bytes){asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];"::"r"(smaddr(d)),"l"(s),"r"(bytes),"r"(smaddr(bar)):"memory");}
constexpr int HS=8;
struct alignas(128) WSHead {uint8_t a[HS][2048],b[HS][8192];};
__device__ void qkv_ws(Args a,unsigned char*memory){
 if(blockIdx.x>=160)return;
 int rowgroup=blockIdx.x/32,head=blockIdx.x%32,row=rowgroup*32;
 auto&p=*(WSHead*)memory;
 half* co_s=(half*)(memory+81920);half* si_s=co_s+4096;
 if(head<24&&threadIdx.x>=288){
  int ti=threadIdx.x-288;
  #pragma unroll
  for(int u=ti;u<512;u+=96){
   int r=row+u/16,c=u%16*8;
   __pipeline_memcpy_async(co_s+u*8,r<a.m?a.cos+r*128+c:a.cos,16,r<a.m?0:16);
   __pipeline_memcpy_async(si_s+u*8,r<a.m?a.sin+r*128+c:a.sin,16,r<a.m?0:16);
  }
  __pipeline_commit();__pipeline_wait_prior(0);
 }

 if(threadIdx.x==256)wait_ready(a.ready+372+rowgroup,a.epoch*32);

 auto*bars=(uint64_t*)(memory+98304);

 if(threadIdx.x>=256 && threadIdx.x<288){
  if(threadIdx.x==256)for(int z=0;z<HS;z++)bulk(p.a[z],a.xq+(rowgroup*32+z)*2048,bars+z,2048);
  for(int kt=HS;kt<32;kt++){
   int slot=kt%HS;asm volatile("bar.sync %0,288;"::"r"(4+slot):"memory");
   if(threadIdx.x==256){expect_bar(bars+slot);bulk(p.b[slot],a.qw+(head*32+kt)*8192,bars+slot,8192);bulk(p.a[slot],a.xq+(rowgroup*32+kt)*2048,bars+slot,2048);}
  }
  for(int slot=0;slot<HS;slot++)asm volatile("bar.sync %0,288;"::"r"(4+slot):"memory");
 }else if(threadIdx.x<256){
  int lane=threadIdx.x%32,warp=threadIdx.x/32,g=lane/4,t=lane%4;

  float sum[2][2][4]={};
  #pragma unroll
  for(int part=0;part<4;part++){
   float d[2][2][4]={};
   for(int chunk=0;chunk<8;chunk++){
    int kt=part*8+chunk,slot=kt%HS;
    wait_hint(bars+slot,(kt/HS)&1);
    #pragma unroll
    for(int kk=0;kk<64;kk+=32){
     uint32_t bw[2][2],aw[2][4];
     unsigned br=warp*16+lane%8+lane/16*8,bc=kk+lane/8%2*16,ba=smaddr(p.b[slot]+swizzle(br,bc));
     asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(bw[0][0]),"=r"(bw[0][1]),"=r"(bw[1][0]),"=r"(bw[1][1]):"r"(ba));
     #pragma unroll
     for(int rr=0;rr<2;rr++){
      unsigned ar=rr*16+lane%16,ac=kk+lane/16*16,aa=smaddr(p.a[slot]+swizzle(ar,ac));
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(aw[rr][0]),"=r"(aw[rr][1]),"=r"(aw[rr][2]),"=r"(aw[rr][3]):"r"(aa));
     }
     
     #pragma unroll
     for(int rr=0;rr<2;rr++)for(int n=0;n<2;n++)mma8(d[rr][n],aw[rr][0],aw[rr][1],aw[rr][2],aw[rr][3],bw[n][0],bw[n][1]);
    }
    asm volatile("bar.arrive %0,288;"::"r"(4+slot):"memory");
   }
   #pragma unroll
   for(int rr=0;rr<2;rr++)for(int n=0;n<2;n++)for(int z=0;z<4;z++)sum[rr][n][z]=__fadd_rn(sum[rr][n][z],d[rr][n][z]);
  }
 sync256();half*tile=(half*)memory;float scale=*a.qas * *a.qws;
 #pragma unroll
 for(int rr=0;rr<2;rr++)for(int n=0;n<2;n++)for(int z=0;z<4;z+=2){
  int r=rr*16+g+z/2*8,c=warp*16+n*8+t*2;
  *(half2*)(tile+r*128+(c^((r&7)*8)))=__floats2half2_rn(sum[rr][n][z]*scale,sum[rr][n][z+1]*scale);
 }
 }
 __syncthreads();
 if(threadIdx.x<256){int lane=threadIdx.x%32,warp=threadIdx.x/32;half*tile=(half*)memory;
 const half* wn=head<16?a.qn:a.kn;
 half2 w0=__halves2half2(wn[lane],wn[lane+32]),w1=__halves2half2(wn[lane+64],wn[lane+96]);
 for(int rr=warp;rr<32;rr+=8){int r=row+rr;float v[4];
  #pragma unroll
  for(int i=0;i<4;i++)v[i]=r<a.m?__half2float(tile[rr*128+((lane+i*32)^((rr&7)*8))]):0.f;
  if(head<24){float ss=v[0]*v[0];
   #pragma unroll
   for(int i=1;i<4;i++)ss=__fadd_rn(ss,v[i]*v[i]);
   #pragma unroll
   for(int shift=1;shift<32;shift*=2)ss=__fadd_rn(ss,__shfl_xor_sync(0xffffffff,ss,shift));
   float inv=rsq(__shfl_sync(0xffffffff,ss,0)/128.f+a.heps);const half*w=head<16?a.qn:a.kn;
   half2 v0=__hmul2(__floats2half2_rn(v[0]*inv,v[1]*inv),w0);
   half2 v1=__hmul2(__floats2half2_rn(v[2]*inv,v[3]*inv),w1);
   __nv_bfloat16*dst=head<16?a.q:a.k;int h=head<16?head:head-16;
   #pragma unroll
   for(int i=0;i<2;i++){
    int c=lane+i*64;
    half2 z=__float2half2_rn(0);
    if(r<a.m){
     const half* co=co_s+rr*128+lane;const half* si=si_s+rr*128+lane;
     z=__hadd2(__hmul2(i?v1:v0,__halves2half2(co[0],co[32])),__hmul2(i?v0:__hneg2(v1),__halves2half2(si[0],si[32])));
    }
    dst[(h*PM+r)*128+c]=__float2bfloat16_rn(__half2float(z.x));
    dst[(h*PM+r)*128+c+32]=__float2bfloat16_rn(__half2float(z.y));
   }
  }else{
   #pragma unroll
   for(int i=0;i<4;i++)a.v[((head-24)*PM+r)*128+lane+i*32]=__float2bfloat16_rn(v[i]);
  }
 }
 publish_fast(a.ready+(head<16?160+rowgroup*32+head:320+head));

 }
 __syncthreads();
}
__device__ void bf_mma(float*d,uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,uint32_t b0,uint32_t b1){
 asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
 :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
}
__device__ uint32_t pairb(__nv_bfloat16 a,__nv_bfloat16 b){return uint32_t(__bfloat16_as_ushort(a))|(uint32_t(__bfloat16_as_ushort(b))<<16);}
#ifndef KEY_TILE
#define KEY_TILE 128
#endif
// Causal online softmax: traverse only visible key tiles, in reverse order.
__device__ void attention(Args a,unsigned char*memory){
 float*scores=(float*)memory;
 __nv_bfloat16*prob=(__nv_bfloat16*)(memory+94464);
 __nv_bfloat16*qs=(__nv_bfloat16*)(memory+8192),*ks=(__nv_bfloat16*)(memory+12288),*vs=(__nv_bfloat16*)(memory+53248);
 float*maxima=(float*)(memory+94208),*denom=maxima,*lse=denom+16,*mix=lse;
 int lane=threadIdx.x%32,warp=threadIdx.x/32,g=lane/4,t=lane%4;
 for(int task=blockIdx.x;task<16*(PM/16);task+=gridDim.x){
  int head=task%16,row=task/16*16;
  const __nv_bfloat16*q=a.q+head*PM*128,*k=a.k+(head/2)*PM*128,*v=a.v+(head/2)*PM*128;
  if(threadIdx.x==0)wait_ready(a.ready+160+row/32*32+head,a.epoch);if(threadIdx.x==32)wait_ready(a.ready+320+16+head/2,a.epoch*5);if(threadIdx.x==64)wait_ready(a.ready+320+24+head/2,a.epoch*5);
  if(threadIdx.x<16){denom[threadIdx.x]=0.f;lse[threadIdx.x]=lse[16+threadIdx.x]=-INFINITY;}
  sync256();
  for(int i=threadIdx.x;i<16*16;i+=256){int rr=i/16,c=i%16*8;
   __pipeline_memcpy_async(qs+rr*128+(c^((rr&7)*8)),q+(row+rr)*128+c,16);}
  for(int i=threadIdx.x;i<(row>=128?160:(row<32?32:row<64?64:128))*16;i+=256){int rr=i/16,c=i%16*8;
   __pipeline_memcpy_async(ks+rr*128+(c^((rr&7)*8)),k+rr*128+c,16,rr<=min(row+15,a.m-1)?0:16);
   __pipeline_memcpy_async(vs+rr*128+(c^((rr&7)*8)),v+rr*128+c,16,rr<=min(row+15,a.m-1)?0:16);}
  __pipeline_commit();__pipeline_wait_prior(0);sync256();float partial[2][2][4]={};
  int last=min(row+15,a.m-1)/KEY_TILE;
  if(last){
   float*score1=(float*)(memory+94464);
   {int base=128;
   if(warp<4){ int keys=0;float d[4]={};
    #pragma unroll
    for(int kk=0;kk<128;kk+=16){
     unsigned ar=lane%16,ac=kk+lane/16*8,aa=__cvta_generic_to_shared(qs+ar*128+(ac^((ar&7)*8)));uint32_t a0,a1,a2,a3,b0=0,b1=0;
     asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(a0),"=r"(a1),"=r"(a2),"=r"(a3):"r"(aa));
     if(base+keys+warp*8<PM){unsigned br=base+keys+warp*8+lane%8,bc=kk+lane/8%2*8,ba=__cvta_generic_to_shared(ks+br*128+(bc^((br&7)*8)));
      asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];":"=r"(b0),"=r"(b1):"r"(ba));}
     bf_mma(d,a0,a1,a2,a3,b0,b1);
    }
    #pragma unroll
    for(int i=0;i<4;i+=2){int rr=g+i/2*8,cc=keys+warp*8+t*2,bound=min(row+rr,a.m-1);
     *(float2*)(score1+rr*32+(cc^((rr&3)*8)))=make_float2(base+cc<=bound?d[i]:-INFINITY,base+cc+1<=bound?d[i+1]:-INFINITY);}
   }
   }
   {int base=0;
   for(int keys=0;keys<128;keys+=64){float d[4]={};
    #pragma unroll
    for(int kk=0;kk<128;kk+=16){
     unsigned ar=lane%16,ac=kk+lane/16*8,aa=__cvta_generic_to_shared(qs+ar*128+(ac^((ar&7)*8)));uint32_t a0,a1,a2,a3,b0=0,b1=0;
     asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(a0),"=r"(a1),"=r"(a2),"=r"(a3):"r"(aa));
     if(base+keys+warp*8<PM){unsigned br=base+keys+warp*8+lane%8,bc=kk+lane/8%2*8,ba=__cvta_generic_to_shared(ks+br*128+(bc^((br&7)*8)));
      asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];":"=r"(b0),"=r"(b1):"r"(ba));}
     bf_mma(d,a0,a1,a2,a3,b0,b1);
    }
    #pragma unroll
    for(int i=0;i<4;i+=2){int rr=g+i/2*8,cc=keys+warp*8+t*2,bound=min(row+rr,a.m-1);
     *(float2*)(scores+rr*KEY_TILE+(cc^((rr&3)*8)))=make_float2(base+cc<=bound?d[i]:-INFINITY,base+cc+1<=bound?d[i+1]:-INFINITY);}
   }
   }
  sync256();
  if(threadIdx.x<64){int block=0;auto*prob=(__nv_bfloat16*)ks;

   // FlashAttention's MMA layout reduces a row across four lanes:
   // each lane owns adjacent pairs in successive eight-column tiles.
   float saved[KEY_TILE/4],mx=-INFINITY;
   int r=threadIdx.x/4,quad=threadIdx.x%4;
   if(threadIdx.x<64){
    #pragma unroll
    for(int j=0;j<128/4;j+=2){int c=j/2*8+quad*2;float2 v=*(float2*)(scores+r*KEY_TILE+(c^((r&3)*8)));saved[j]=v.x;saved[j+1]=v.y;mx=fmaxf(mx,fmaxf(v.x,v.y));}
    mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,2));mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,1));
   }

   if(threadIdx.x<64){
    float scaled=isinf(mx)?0.f:__fmul_rn(mx,0.08838834764831845f*1.4426950408889634f),sum=0.f;
    #pragma unroll
    for(int j=0;j<128/4;j++){
     float z=exp2f(__fmul_rn(saved[j],0.08838834764831845f*1.4426950408889634f)-scaled);sum=__fadd_rn(sum,z);
     int c=j/2*8+quad*2+j%2;prob[r*KEY_TILE+(c^((r&7)*8))]=__float2bfloat16_rn(z);
    }
    sum=__fadd_rn(sum,__shfl_xor_sync(0xffffffff,sum,2));sum=__fadd_rn(sum,__shfl_xor_sync(0xffffffff,sum,1));
    if(!quad){denom[r]=sum;if(last)lse[block*16+r]=sum>0.f?__fmul_rn(mx,0.08838834764831845f)+__logf(sum):-INFINITY;}
   }
  }
  else if(threadIdx.x<128){int block=1;auto*prob=(__nv_bfloat16*)ks+2048;

   // FlashAttention's MMA layout reduces a row across four lanes:
   // each lane owns adjacent pairs in successive eight-column tiles.
   float saved[KEY_TILE/4],mx=-INFINITY;
   int r=(threadIdx.x-64)/4,quad=threadIdx.x%4;
   if(threadIdx.x<128){
    #pragma unroll
    for(int j=0;j<32/4;j+=2){int c=j/2*8+quad*2;float2 v=*(float2*)(score1+r*32+(c^((r&3)*8)));saved[j]=v.x;saved[j+1]=v.y;mx=fmaxf(mx,fmaxf(v.x,v.y));}
    mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,2));mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,1));
   }

   if(threadIdx.x<128){
    float scaled=isinf(mx)?0.f:__fmul_rn(mx,0.08838834764831845f*1.4426950408889634f),sum=0.f;
    #pragma unroll
    for(int j=0;j<32/4;j++){
     float z=exp2f(__fmul_rn(saved[j],0.08838834764831845f*1.4426950408889634f)-scaled);sum=__fadd_rn(sum,z);
     int c=j/2*8+quad*2+j%2;prob[r*KEY_TILE+(c^((r&7)*8))]=__float2bfloat16_rn(z);
    }
    sum=__fadd_rn(sum,__shfl_xor_sync(0xffffffff,sum,2));sum=__fadd_rn(sum,__shfl_xor_sync(0xffffffff,sum,1));
    if(!quad){denom[48+r]=sum;if(last)lse[block*16+r]=sum>0.f?__fmul_rn(mx,0.08838834764831845f)+__logf(sum):-INFINITY;}
   }
  }
  sync256();
  if(last && threadIdx.x<16){int rr=threadIdx.x;float mx=fmaxf(lse[rr],lse[16+rr]);float total=expf(lse[rr]-mx)+expf(lse[16+rr]-mx);float joined=logf(total)+mx;
   mix[rr]=expf(lse[rr]-joined);mix[16+rr]=expf(lse[16+rr]-joined);}
  {int base=128;auto*prob=(__nv_bfloat16*)ks+2048;float out[2][4]={};

   #pragma unroll
   for(int cc=0;cc<2;cc++){

    int col=cc*64+warp*8+g;
    for(int kk=0;kk<32;kk+=16){
     unsigned ar=lane%16,ac=kk+lane/16*8,aa=__cvta_generic_to_shared(prob+ar*KEY_TILE+(ac^((ar&7)*8)));uint32_t a0,a1,a2,a3,b0=0,b1=0;
     asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(a0),"=r"(a1),"=r"(a2),"=r"(a3):"r"(aa));
     if(base+kk<PM){unsigned br=base+kk+lane%16,bc=cc*64+warp*8,ba=__cvta_generic_to_shared(vs+br*128+(bc^((br&7)*8)));
      asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1},[%2];":"=r"(b0),"=r"(b1):"r"(ba));}
     bf_mma(out[cc],a0,a1,a2,a3,b0,b1);
    }
   }

   #pragma unroll
   for(int cc=0;cc<2;cc++)for(int i=0;i<4;i++){int rr=g+i/2*8;float h=denom[rr+48];partial[1][cc][i]=h>0.f?__fmul_rn(out[cc][i],__fdividef(1.f,h)):0.f;}
  }
  {int base=0;auto*prob=(__nv_bfloat16*)ks+0;float out[2][4]={};

   #pragma unroll
   for(int cc=0;cc<2;cc++){

    int col=cc*64+warp*8+g;
    for(int kk=0;kk<128;kk+=16){
     unsigned ar=lane%16,ac=kk+lane/16*8,aa=__cvta_generic_to_shared(prob+ar*KEY_TILE+(ac^((ar&7)*8)));uint32_t a0,a1,a2,a3,b0=0,b1=0;
     asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(a0),"=r"(a1),"=r"(a2),"=r"(a3):"r"(aa));
     if(base+kk<PM){unsigned br=base+kk+lane%16,bc=cc*64+warp*8,ba=__cvta_generic_to_shared(vs+br*128+(bc^((br&7)*8)));
      asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1},[%2];":"=r"(b0),"=r"(b1):"r"(ba));}
     bf_mma(out[cc],a0,a1,a2,a3,b0,b1);
    }
   }

   #pragma unroll
   for(int cc=0;cc<2;cc++)for(int i=0;i<4;i++){int rr=g+i/2*8;float h=denom[rr+0];partial[0][cc][i]=h>0.f?__fmul_rn(out[cc][i],__fdividef(1.f,h)):0.f;}
  }

  }else   for(int block=last;block>=0;block--){
   int base=block*KEY_TILE;float out[2][4]={};
   if(block || row<32){
   if(warp<4){ int keys=0;float d[4]={};
    #pragma unroll
    for(int kk=0;kk<128;kk+=16){
     unsigned ar=lane%16,ac=kk+lane/16*8,aa=__cvta_generic_to_shared(qs+ar*128+(ac^((ar&7)*8)));uint32_t a0,a1,a2,a3,b0=0,b1=0;
     asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(a0),"=r"(a1),"=r"(a2),"=r"(a3):"r"(aa));
     if(base+keys+warp*8<PM){unsigned br=base+keys+warp*8+lane%8,bc=kk+lane/8%2*8,ba=__cvta_generic_to_shared(ks+br*128+(bc^((br&7)*8)));
      asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];":"=r"(b0),"=r"(b1):"r"(ba));}
     bf_mma(d,a0,a1,a2,a3,b0,b1);
    }
    #pragma unroll
    for(int i=0;i<4;i+=2){int rr=g+i/2*8,cc=keys+warp*8+t*2,bound=min(row+rr,a.m-1);
     *(float2*)(scores+rr*KEY_TILE+(cc^((rr&3)*8)))=make_float2(base+cc<=bound?d[i]:-INFINITY,base+cc+1<=bound?d[i+1]:-INFINITY);}
   }
   sync256();
   // FlashAttention's MMA layout reduces a row across four lanes:
   // each lane owns adjacent pairs in successive eight-column tiles.
   float saved[KEY_TILE/4],mx=-INFINITY;
   int r=threadIdx.x/4,quad=threadIdx.x%4;
   if(threadIdx.x<64){
    #pragma unroll
    for(int j=0;j<32/4;j+=2){int c=j/2*8+quad*2;float2 v=*(float2*)(scores+r*KEY_TILE+(c^((r&3)*8)));saved[j]=v.x;saved[j+1]=v.y;mx=fmaxf(mx,fmaxf(v.x,v.y));}
    mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,2));mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,1));
   }

   if(threadIdx.x<64){
    float scaled=isinf(mx)?0.f:__fmul_rn(mx,0.08838834764831845f*1.4426950408889634f),sum=0.f;
    #pragma unroll
    for(int j=0;j<32/4;j++){
     float z=exp2f(__fmul_rn(saved[j],0.08838834764831845f*1.4426950408889634f)-scaled);sum=__fadd_rn(sum,z);
     int c=j/2*8+quad*2+j%2;prob[r*KEY_TILE+(c^((r&7)*8))]=__float2bfloat16_rn(z);
    }
    sum=__fadd_rn(sum,__shfl_xor_sync(0xffffffff,sum,2));sum=__fadd_rn(sum,__shfl_xor_sync(0xffffffff,sum,1));
    if(!quad){denom[r]=sum;if(last)lse[block*16+r]=sum>0.f?__fmul_rn(mx,0.08838834764831845f)+__logf(sum):-INFINITY;}
   }
   sync256();
   #pragma unroll
   for(int cc=0;cc<2;cc++){

    int col=cc*64+warp*8+g;
    for(int kk=0;kk<32;kk+=16){
     unsigned ar=lane%16,ac=kk+lane/16*8,aa=__cvta_generic_to_shared(prob+ar*KEY_TILE+(ac^((ar&7)*8)));uint32_t a0,a1,a2,a3,b0=0,b1=0;
     asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(a0),"=r"(a1),"=r"(a2),"=r"(a3):"r"(aa));
     if(base+kk<PM){unsigned br=base+kk+lane%16,bc=cc*64+warp*8,ba=__cvta_generic_to_shared(vs+br*128+(bc^((br&7)*8)));
      asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1},[%2];":"=r"(b0),"=r"(b1):"r"(ba));}
     bf_mma(out[cc],a0,a1,a2,a3,b0,b1);
    }
   }
   }else if(row<64){
   for(int keys=0;keys<64;keys+=64){float d[4]={};
    #pragma unroll
    for(int kk=0;kk<128;kk+=16){
     unsigned ar=lane%16,ac=kk+lane/16*8,aa=__cvta_generic_to_shared(qs+ar*128+(ac^((ar&7)*8)));uint32_t a0,a1,a2,a3,b0=0,b1=0;
     asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(a0),"=r"(a1),"=r"(a2),"=r"(a3):"r"(aa));
     if(base+keys+warp*8<PM){unsigned br=base+keys+warp*8+lane%8,bc=kk+lane/8%2*8,ba=__cvta_generic_to_shared(ks+br*128+(bc^((br&7)*8)));
      asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];":"=r"(b0),"=r"(b1):"r"(ba));}
     bf_mma(d,a0,a1,a2,a3,b0,b1);
    }
    #pragma unroll
    for(int i=0;i<4;i+=2){int rr=g+i/2*8,cc=keys+warp*8+t*2,bound=min(row+rr,a.m-1);
     *(float2*)(scores+rr*KEY_TILE+(cc^((rr&3)*8)))=make_float2(base+cc<=bound?d[i]:-INFINITY,base+cc+1<=bound?d[i+1]:-INFINITY);}
   }
   sync256();
   // FlashAttention's MMA layout reduces a row across four lanes:
   // each lane owns adjacent pairs in successive eight-column tiles.
   float saved[KEY_TILE/4],mx=-INFINITY;
   int r=threadIdx.x/4,quad=threadIdx.x%4;
   if(threadIdx.x<64){
    #pragma unroll
    for(int j=0;j<64/4;j+=2){int c=j/2*8+quad*2;float2 v=*(float2*)(scores+r*KEY_TILE+(c^((r&3)*8)));saved[j]=v.x;saved[j+1]=v.y;mx=fmaxf(mx,fmaxf(v.x,v.y));}
    mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,2));mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,1));
   }

   if(threadIdx.x<64){
    float scaled=isinf(mx)?0.f:__fmul_rn(mx,0.08838834764831845f*1.4426950408889634f),sum=0.f;
    #pragma unroll
    for(int j=0;j<64/4;j++){
     float z=exp2f(__fmul_rn(saved[j],0.08838834764831845f*1.4426950408889634f)-scaled);sum=__fadd_rn(sum,z);
     int c=j/2*8+quad*2+j%2;prob[r*KEY_TILE+(c^((r&7)*8))]=__float2bfloat16_rn(z);
    }
    sum=__fadd_rn(sum,__shfl_xor_sync(0xffffffff,sum,2));sum=__fadd_rn(sum,__shfl_xor_sync(0xffffffff,sum,1));
    if(!quad){denom[r]=sum;if(last)lse[block*16+r]=sum>0.f?__fmul_rn(mx,0.08838834764831845f)+__logf(sum):-INFINITY;}
   }
   sync256();
   #pragma unroll
   for(int cc=0;cc<2;cc++){

    int col=cc*64+warp*8+g;
    for(int kk=0;kk<64;kk+=16){
     unsigned ar=lane%16,ac=kk+lane/16*8,aa=__cvta_generic_to_shared(prob+ar*KEY_TILE+(ac^((ar&7)*8)));uint32_t a0,a1,a2,a3,b0=0,b1=0;
     asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(a0),"=r"(a1),"=r"(a2),"=r"(a3):"r"(aa));
     if(base+kk<PM){unsigned br=base+kk+lane%16,bc=cc*64+warp*8,ba=__cvta_generic_to_shared(vs+br*128+(bc^((br&7)*8)));
      asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1},[%2];":"=r"(b0),"=r"(b1):"r"(ba));}
     bf_mma(out[cc],a0,a1,a2,a3,b0,b1);
    }
   }
   }else{
   for(int keys=0;keys<128;keys+=64){float d[4]={};
    #pragma unroll
    for(int kk=0;kk<128;kk+=16){
     unsigned ar=lane%16,ac=kk+lane/16*8,aa=__cvta_generic_to_shared(qs+ar*128+(ac^((ar&7)*8)));uint32_t a0,a1,a2,a3,b0=0,b1=0;
     asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(a0),"=r"(a1),"=r"(a2),"=r"(a3):"r"(aa));
     if(base+keys+warp*8<PM){unsigned br=base+keys+warp*8+lane%8,bc=kk+lane/8%2*8,ba=__cvta_generic_to_shared(ks+br*128+(bc^((br&7)*8)));
      asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];":"=r"(b0),"=r"(b1):"r"(ba));}
     bf_mma(d,a0,a1,a2,a3,b0,b1);
    }
    #pragma unroll
    for(int i=0;i<4;i+=2){int rr=g+i/2*8,cc=keys+warp*8+t*2,bound=min(row+rr,a.m-1);
     *(float2*)(scores+rr*KEY_TILE+(cc^((rr&3)*8)))=make_float2(base+cc<=bound?d[i]:-INFINITY,base+cc+1<=bound?d[i+1]:-INFINITY);}
   }
   sync256();
   // FlashAttention's MMA layout reduces a row across four lanes:
   // each lane owns adjacent pairs in successive eight-column tiles.
   float saved[KEY_TILE/4],mx=-INFINITY;
   int r=threadIdx.x/4,quad=threadIdx.x%4;
   if(threadIdx.x<64){
    #pragma unroll
    for(int j=0;j<128/4;j+=2){int c=j/2*8+quad*2;float2 v=*(float2*)(scores+r*KEY_TILE+(c^((r&3)*8)));saved[j]=v.x;saved[j+1]=v.y;mx=fmaxf(mx,fmaxf(v.x,v.y));}
    mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,2));mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,1));
   }

   if(threadIdx.x<64){
    float scaled=isinf(mx)?0.f:__fmul_rn(mx,0.08838834764831845f*1.4426950408889634f),sum=0.f;
    #pragma unroll
    for(int j=0;j<128/4;j++){
     float z=exp2f(__fmul_rn(saved[j],0.08838834764831845f*1.4426950408889634f)-scaled);sum=__fadd_rn(sum,z);
     int c=j/2*8+quad*2+j%2;prob[r*KEY_TILE+(c^((r&7)*8))]=__float2bfloat16_rn(z);
    }
    sum=__fadd_rn(sum,__shfl_xor_sync(0xffffffff,sum,2));sum=__fadd_rn(sum,__shfl_xor_sync(0xffffffff,sum,1));
    if(!quad){denom[r]=sum;if(last)lse[block*16+r]=sum>0.f?__fmul_rn(mx,0.08838834764831845f)+__logf(sum):-INFINITY;}
   }
   sync256();
   #pragma unroll
   for(int cc=0;cc<2;cc++){

    int col=cc*64+warp*8+g;
    for(int kk=0;kk<128;kk+=16){
     unsigned ar=lane%16,ac=kk+lane/16*8,aa=__cvta_generic_to_shared(prob+ar*KEY_TILE+(ac^((ar&7)*8)));uint32_t a0,a1,a2,a3,b0=0,b1=0;
     asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(a0),"=r"(a1),"=r"(a2),"=r"(a3):"r"(aa));
     if(base+kk<PM){unsigned br=base+kk+lane%16,bc=cc*64+warp*8,ba=__cvta_generic_to_shared(vs+br*128+(bc^((br&7)*8)));
      asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1},[%2];":"=r"(b0),"=r"(b1):"r"(ba));}
     bf_mma(out[cc],a0,a1,a2,a3,b0,b1);
    }
   }
   }
   #pragma unroll
   for(int cc=0;cc<2;cc++)for(int i=0;i<4;i++){int rr=g+i/2*8;partial[block][cc][i]=denom[rr]>0.f?__fmul_rn(out[cc][i],__fdividef(1.f,denom[rr])):0.f;}
   sync256();
  }
  if(last)sync256();
  float inv_scale=__fdividef(1.f,*a.oas);
  #pragma unroll
  for(int cc=0;cc<2;cc++)for(int i=0;i<4;i+=2){
   int r=g+i/2*8,c=cc*64+warp*8+t*2;
   float z0=__bfloat162float(__float2bfloat16_rn((last?__fadd_rn(__fmul_rn(partial[0][cc][i],mix[r]),__fmul_rn(partial[1][cc][i],mix[16+r])):__fadd_rn(partial[0][cc][i],0.f))));
   float z1=__bfloat162float(__float2bfloat16_rn((last?__fadd_rn(__fmul_rn(partial[0][cc][i+1],mix[r]),__fmul_rn(partial[1][cc][i+1],mix[16+r])):__fadd_rn(partial[0][cc][i+1],0.f))));
   *(uint16_t*)(a.aq+((row+r)/32*32+head*2+c/64)*2048+swizzle((row+r)%32,c%64))=enc2(z0,z1,inv_scale);
  }
  publish_fast(a.ready+352+row/32);
 }
}
__device__ void gate(Args a){
 for(int i=blockIdx.x*256+threadIdx.x;i<PM*6144;i+=gridDim.x*256){int r=i/6144,c=i%6144;float g=__half2float(a.gu[r*12288+c]),u=__half2float(a.gu[r*12288+c+6144]);float v=hf(__fdiv_rn(g,1.f+expf(-g)));a.uq[i]=enc(hf(v*u),*a.das);}
}
__device__ void stamp(Args a,int i){if(a.timing && !threadIdx.x){uint64_t t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t));a.timing[blockIdx.x*10+i]=t;}}

struct alignas(16) GatePipe {
 uint8_t a[2][3][32*64],b[2][3][96*64],u[2][3][96*64];
};
__device__ void gate_weight(GatePipe&p,int group,int slot,int kt,Args a,int row,int col){
 int tid=threadIdx.x%192;
 for(int i=tid;i<128;i+=192){int rr=i/4,k=i%4*16;
  __pipeline_memcpy_async(p.a[group][slot]+swizzle(rr,k),a.aq+(row+rr)*2048+kt*64+k,16);}

 for(int i=tid;i<384;i+=192){int r=i/4,k=i%4*16;
  __pipeline_memcpy_async(p.b[group][slot]+swizzle(r,k),a.uw+(col/96*32+kt)*12288+swizzle(r,k),16);
  __pipeline_memcpy_async(p.u[group][slot]+swizzle(r,k),a.uw+(col/96*32+kt)*12288+6144+swizzle(r,k),16);
 }
 __pipeline_commit();
}
__device__ void gate_tail(Args a,unsigned char*memory){
 auto&p=*(GatePipe*)memory;
 int rowgroup=4,row=128,ordinal=blockIdx.x-128;
 int ctas=42,group=threadIdx.x/192;
 int lane=threadIdx.x%32,warp=threadIdx.x/32%6,g=lane/4,t=lane%4;
 if(!threadIdx.x)wait_ready(a.ready+362+rowgroup,a.epoch*32);
 __syncthreads();
 for(int ct=ordinal+group*ctas;ct<64;ct+=ctas*2){
  int col=ct*96;float d[1][4][4]={},u[1][4][4]={};
  gate_weight(p,group,0,0,a,row,col);gate_weight(p,group,1,1,a,row,col);gate_weight(p,group,2,2,a,row,col);
  for(int kt=0;kt<32;kt++){
   if(kt<30)__pipeline_wait_prior(2);else if(kt==30)__pipeline_wait_prior(1);else __pipeline_wait_prior(0);
   asm volatile("bar.sync %0,192;"::"r"(1+group):"memory");int slot=kt%3;
   uint32_t ar[2][4],br[2][4][2],ur[2][4][2];
   #pragma unroll
   for(int kk=0;kk<2;kk++){
    #pragma unroll
    for(int n=0;n<4;n+=2){
     int brw=warp%3*32+(n+lane/16)*8+lane%8,bc=kk*32+lane/8%2*16;
     unsigned ba=__cvta_generic_to_shared(p.b[group][slot]+swizzle(brw,bc));
     unsigned ua=__cvta_generic_to_shared(p.u[group][slot]+swizzle(brw,bc));
     asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(br[kk][n][0]),"=r"(br[kk][n][1]),"=r"(br[kk][n+1][0]),"=r"(br[kk][n+1][1]):"r"(ba));
     asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(ur[kk][n][0]),"=r"(ur[kk][n][1]),"=r"(ur[kk][n+1][0]),"=r"(ur[kk][n+1][1]):"r"(ua));
    }
    unsigned aa=__cvta_generic_to_shared(p.a[group][slot]+swizzle(warp/3*16+lane%16,kk*32+lane/16*16));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(ar[kk][0]),"=r"(ar[kk][1]),"=r"(ar[kk][2]),"=r"(ar[kk][3]):"r"(aa));
   }
   #pragma unroll
   for(int kk=0;kk<2;kk++)for(int n=0;n<4;n++){
    mma8(d[0][n],ar[kk][0],ar[kk][1],ar[kk][2],ar[kk][3],br[kk][n][0],br[kk][n][1]);
    mma8(u[0][n],ar[kk][0],ar[kk][1],ar[kk][2],ar[kk][3],ur[kk][n][0],ur[kk][n][1]);
   }
   asm volatile("bar.sync %0,192;"::"r"(1+group):"memory");
   if(kt+3<32)gate_weight(p,group,slot,kt+3,a,row,col);
  }
  float gs=*a.uas * *a.gws,us=*a.uas * *a.uws,inv=__fdividef(1.f,*a.das);
  #pragma unroll
  for(int rr=0;rr<1;rr++)for(int n=0;n<4;n++)for(int i=0;i<4;i+=2){
   int r=row+warp/3*16+g+i/2*8,c=col+warp%3*32+n*8+t*2;
   float z0=hf(__fadd_rn(0.f,d[rr][n][i])*gs),v0=hf(__fadd_rn(0.f,u[rr][n][i])*us);
   float z1=hf(__fadd_rn(0.f,d[rr][n][i+1])*gs),v1=hf(__fadd_rn(0.f,u[rr][n][i+1])*us);
   z0=exact_fast_silu(z0);z1=exact_fast_silu(z1);
   *(uint16_t*)(a.uq+(rowgroup*96+c/64)*2048+swizzle(r%32,c%64))=enc2(hf(z0*v0),hf(z1*v1),inv);
  }
  asm volatile("fence.proxy.async.global;":::"memory");
  asm volatile("bar.sync %0,192;"::"r"(1+group):"memory");
  if(threadIdx.x%192==0){cuda::atomic_ref<unsigned,cuda::thread_scope_device> flag(a.ready[380+rowgroup*4+col/1536]);flag.fetch_add(1,cuda::memory_order_release);}
  asm volatile("bar.sync %0,192;"::"r"(1+group):"memory");
 }
 __syncthreads();
}



struct alignas(16) WideGatePipe {uint8_t a[3][64*64],b[3][96*64],u[3][96*64];};
__device__ void wide_gate_load(WideGatePipe&p,Args a,int slot,int kt,int row,int col){
 int tid=threadIdx.x;
 if(tid<256){int rr=tid/4,k=tid%4*16;__pipeline_memcpy_async(p.a[slot]+swizzle(rr,k),a.aq+(row+rr)*2048+kt*64+k,16);}
 int rr=tid/4,k=tid%4*16;
 __pipeline_memcpy_async(p.b[slot]+swizzle(rr,k),a.uw+(col+rr)*2048+kt*64+k,16);
 __pipeline_memcpy_async(p.u[slot]+swizzle(rr,k),a.uw+(6144+col+rr)*2048+kt*64+k,16);
 __pipeline_commit();
}

constexpr int GS=3;
struct alignas(128) GateWS8 {
 uint8_t a[GS][4096],pad[24576-GS*4096],bu[GS][12288];uint64_t full[GS],empty[GS];
};
__device__ void gate_ws8_stage(GateWS8&p,Args a,int slot,int kt,int row,int col,const CUtensorMap&am){
 int tid=threadIdx.x-256;

 if(tid==0){
  unsigned bar=smaddr(p.full+slot);
  asm volatile("mbarrier.arrive.expect_tx.shared.b64 _,[%0],16384;"::"r"(bar):"memory");
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1,{%2,%3}],[%4];"::"r"(smaddr(p.a[slot])),"l"(&am),"r"(kt*64),"r"(row),"r"(bar):"memory");
  const uint8_t*w=a.uw+(col/96*32+kt)*12288;
  bulk(p.bu[slot],w,p.full+slot,12288);
 }
}

struct alignas(128) KGTail {
 uint8_t a[2][4096],w[2][2][12288];
 uint64_t full[2],empty[2];
};
constexpr int DS=4;
struct alignas(128) DownWS{uint8_t a[4][DS][2048],b[4][DS][4096];};
__device__ void predown(Args a,unsigned char*memory){
 const int ordinal=blockIdx.x/5;
 if(ordinal>=32)return;
 const int group=(threadIdx.x-256)/32,lane=threadIdx.x%32;
 if(threadIdx.x<256)return;
 auto&p=*(DownWS*)memory;auto*bars=(uint64_t*)(memory+98304)+group*DS;auto*empty=bars+4*DS;
 if(threadIdx.x>=256 && !lane){for(int z=0;z<DS;z++){init_bar(bars+z);asm volatile("mbarrier.init.shared.b64 [%0],2;"::"r"(smaddr(empty+z)):"memory");}}

 if(threadIdx.x>=256 && !lane){
  asm volatile("fence.mbarrier_init.release.cluster;":::"memory");
  for(int z=0;z<4;z++){
   asm volatile("mbarrier.arrive.expect_tx.shared.b64 _,[%0],6144;"::"r"(smaddr(bars+z)):"memory");
   bulk(p.b[group][z],a.dw+(ordinal*96+group*24+z)*4096,bars+z,4096);
  }
 }
}
__device__ void gate_last(Args a,unsigned char*memory,const CUtensorMap&am){
 auto&p=*(KGTail*)memory;
 int col=(blockIdx.x-128+22)%42;
 if(col>=32){asm volatile("fence.proxy.async.shared::cta;":::"memory");__syncthreads();predown(a,memory);return;}
 int tid=threadIdx.x,lane=tid%32,warp=tid/32,g=lane/4,t=lane%4;
 int wb=warp/4,kind=warp/2%2,cn=warp%2;
 asm volatile("fence.proxy.async.shared::cta;":::"memory");
 __syncthreads();

 float acc[2][6][4]={};
 if(tid>=256){
  if(tid==256){
   wait_ready(a.ready+366,a.epoch*32);for(int kt=0;kt<32;kt++){
    int slot=kt%2;
    if(kt>=2)wait_hint(&p.empty[slot],(kt/2-1)&1);
    unsigned bar=smaddr(p.full+slot);
    if(kt>=1)asm volatile("mbarrier.arrive.expect_tx.shared.b64 _,[%0],28672;"::"r"(bar):"memory");
    if(kt>=1)for(int k=0;k<2;k++)bulk(p.w[slot][k],a.uw+((col*2+k)*32+kt)*12288,p.full+slot,12288);
    
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1,{%2,128}],[%3];"::"r"(smaddr(p.a[slot])),"l"(&am),"r"(kt*64),"r"(bar):"memory");
   }
  }
 }else{
  for(int kt=0;kt<32;kt++){
   int slot=kt%2;
   wait_hint(p.full+slot,(kt/2)&1);
   #pragma unroll
   for(int ki=0;ki<2;ki++){
    uint32_t ar[2][4],bw[6][2];const uint8_t*w=p.w[slot][wb]+kind*6144;
    #pragma unroll
    for(int n=0;n<6;n+=2){
     unsigned ba=smaddr(w+swizzle(cn*48+n*8+lane%8+lane/16*8,ki*32+lane/8%2*16));
     asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(bw[n][0]),"=r"(bw[n][1]),"=r"(bw[n+1][0]),"=r"(bw[n+1][1]):"r"(ba));
    }
    #pragma unroll
    for(int rr=0;rr<2;rr++){
     unsigned aa=smaddr(p.a[slot]+swizzle(rr*16+lane%16,ki*32+lane/16*16));
     asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(ar[rr][0]),"=r"(ar[rr][1]),"=r"(ar[rr][2]),"=r"(ar[rr][3]):"r"(aa));
    }
    if(ki==1){__syncwarp();if(!lane)asm volatile("mbarrier.arrive.shared.b64 _,[%0];"::"r"(smaddr(p.empty+slot)):"memory");}
    #pragma unroll
    for(int n=0;n<6;n++)for(int rr=0;rr<2;rr++)mma8(acc[rr][n],ar[rr][0],ar[rr][1],ar[rr][2],ar[rr][3],bw[n][0],bw[n][1]);
   }
  }
 }
 asm volatile("fence.proxy.async.shared::cta;":::"memory");
 __syncthreads();half*tmp=(half*)memory;
 float gs=*a.uas * *a.gws,us=*a.uas * *a.uws,inv=__fdividef(1.f,*a.das);
 if(tid<256){float scale=kind?us:gs;
  #pragma unroll
  for(int rr=0;rr<2;rr++)for(int n=0;n<6;n++)for(int i=0;i<4;i+=2){
   int mr=rr*16+g+i/2*8,nc=wb*96+cn*48+n*8+t*2;
   *(half2*)(tmp+kind*6144+mr*192+(nc^((mr&3)*8)))=__floats2half2_rn(__fadd_rn(0.f,acc[rr][n][i])*scale,__fadd_rn(0.f,acc[rr][n][i+1])*scale);
  }
 }
 predown(a,memory);
 __syncthreads();
 for(int i=tid*2;i<6144;i+=768){int rr=i/192,cc=i%192;
  float2 gv=__half22float2(*(half2*)(tmp+rr*192+(cc^((rr&3)*8))));
  float2 uv=__half22float2(*(half2*)(tmp+6144+rr*192+(cc^((rr&3)*8))));
  int mr=128+rr,nc=col*192+cc;
  *(uint16_t*)(a.uq+(mr/32*96+nc/64)*2048+swizzle(mr%32,nc%64))=enc2(hf(exact_fast_silu(gv.x)*uv.x),hf(exact_fast_silu(gv.y)*uv.y),inv);
 }
 asm volatile("fence.proxy.async.global;":::"memory");__syncthreads();
 if(!tid){asm volatile("red.release.gpu.global.add.u32 [%0], 2;"::"l"(a.ready+396+col/8):"memory");}
 __syncthreads();
}
__device__ void gate_balanced(Args a,unsigned char*memory,const CUtensorMap&am){
 if(blockIdx.x>=128){gate_last(a,memory,am);return;}
 auto&p=*(GateWS8*)memory;
 int tid=threadIdx.x,warp=tid/32,lane=tid%32,g=lane/4,t=lane%4;
 int row=blockIdx.x/64*64,col=blockIdx.x%64*96;

 int kind=warp/4,wn=warp%4;float acc[4][3][4]={};
 if(tid>=256){
  if(tid==256){
  wait_ready(a.ready+362+row/32,a.epoch*32);wait_ready(a.ready+362+row/32+1,a.epoch*32);
  for(int step=0;step<2;step++){
   asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1,{%2,%3}],[%4];"::"r"(smaddr(p.a[step])),"l"(&am),"r"(step*64),"r"(row),"r"(smaddr(p.full+step)):"memory");
  }
  for(int step=2;step<GS;step++)gate_ws8_stage(p,a,step,step,row,col,am);

  for(int kt=GS;kt<32;kt++){
   int slot=kt%GS;wait_hint(p.empty+slot,((kt/GS)-1)&1);
   gate_ws8_stage(p,a,slot,kt,row,col,am);}
  }
 }else{
  for(int kt=0;kt<32;kt++){
   int slot=kt%GS;wait_hint(p.full+slot,(kt/GS)&1);
   #pragma unroll
   for(int ki=0;ki<2;ki++){
    uint32_t ar[4][4],bw[3][2];const uint8_t*w=p.bu[slot]+kind*6144;
    #pragma unroll
    for(int n=0;n<3;n++){
     unsigned ba=smaddr(w+swizzle(wn*24+n*8+lane%8,ki*32+lane/8%2*16));
     asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];":"=r"(bw[n][0]),"=r"(bw[n][1]):"r"(ba));
    }
    #pragma unroll
    for(int rr=0;rr<4;rr++){
     unsigned aa=smaddr(p.a[slot]+swizzle(rr*16+lane%16,ki*32+lane/16*16));
     asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(ar[rr][0]),"=r"(ar[rr][1]),"=r"(ar[rr][2]),"=r"(ar[rr][3]):"r"(aa));
    }
    if(ki==1&&kt+GS<32){__syncwarp();if(lane==0)asm volatile("mbarrier.arrive.shared.b64 _,[%0];"::"r"(smaddr(p.empty+slot)):"memory");}
    #pragma unroll
    for(int n=0;n<3;n++)for(int rr=0;rr<4;rr++)mma8(acc[rr][n],ar[rr][0],ar[rr][1],ar[rr][2],ar[rr][3],bw[n][0],bw[n][1]);
   }
  }
 }
 asm volatile("fence.proxy.async.shared::cta;":::"memory");
 __syncthreads();half*tmp=(half*)memory;
 float gs=*a.uas * *a.gws,us=*a.uas * *a.uws,inv=__fdividef(1.f,*a.das);
 if(tid<256){float scale=kind?us:gs;
  #pragma unroll
  for(int rr=0;rr<4;rr++)for(int n=0;n<3;n++)for(int i=0;i<4;i+=2){
   int mr=rr*16+g+i/2*8,nc=wn*24+n*8+t*2;
   *(half2*)(tmp+kind*6144+mr*96+(nc^((mr&3)*8)))=__floats2half2_rn(__fadd_rn(0.f,acc[rr][n][i])*scale,__fadd_rn(0.f,acc[rr][n][i+1])*scale);
  }
 }
 predown(a,memory);
 __syncthreads();
 for(int i=tid*2;i<6144;i+=768){int rr=i/96,cc=i%96;
  float2 gv=__half22float2(*(half2*)(tmp+rr*96+(cc^((rr&3)*8))));
  float2 uv=__half22float2(*(half2*)(tmp+6144+rr*96+(cc^((rr&3)*8))));
  int mr=row+rr,nc=col+cc;
  *(uint16_t*)(a.uq+(mr/32*96+nc/64)*2048+swizzle(mr%32,nc%64))=enc2(hf(exact_fast_silu(gv.x)*uv.x),hf(exact_fast_silu(gv.y)*uv.y),inv);
 }
 asm volatile("fence.proxy.async.global;":::"memory");
 __syncthreads();if(!tid){for(int rg=row/32;rg<row/32+2;rg++){asm volatile("red.release.gpu.global.add.u32 [%0], 1;"::"l"(a.ready+380+rg*4+col/1536):"memory");}}
 __syncthreads();
}

__device__ void down_ws(Args a,unsigned char*memory){
 int rowgroup=blockIdx.x%5,ordinal=blockIdx.x/5;if(ordinal>=32)return;
 float scale=*a.das * *a.dws;
 int row=rowgroup*32,col=ordinal*64;
 int group=threadIdx.x<256?threadIdx.x/64:(threadIdx.x-256)/32;
 int lane=threadIdx.x%32,warp=threadIdx.x/32%2,g=lane/4,t=lane%4;
 auto&p=*(DownWS*)memory;auto*bars=(uint64_t*)(memory+98304)+group*DS;auto*empty=bars+4*DS;
 __syncthreads();
 if(threadIdx.x>=256 && !lane){
  wait_ready(a.ready+380+rowgroup*4+group,a.epoch*16);
  for(int z=0;z<DS;z++)bulk(p.a[group][z],a.uq+(rowgroup*96+group*24+z)*2048,bars+z,2048);
 }
 uint2 earlyres[2],deepres[2];
 #pragma unroll
 for(int step=0;step<2;step++){
  int ii=threadIdx.x*4+step*1536,r=row+ii/64,c=col+ii%64;
  if(ii<2048 && r<a.m){
    earlyres[step]=*(const uint2*)(a.residual+r*2048+c);
    if(a.deep&&a.map[r]>=0) deepres[step]=*(const uint2*)(a.deep+a.map[r]*2048+c);
  }
 }
 float d[2][4][4]={};
 if(threadIdx.x>=256){
  for(int kt=DS;kt<24;kt++){
   int slot=kt%DS;
   if(!lane)wait_hint(empty+slot,((kt/DS)-1)&1);__syncwarp();
   if(!lane){
    asm volatile("mbarrier.arrive.expect_tx.shared.b64 _,[%0],6144;"::"r"(smaddr(bars+slot)):"memory");
    bulk(p.b[group][slot],a.dw+(ordinal*96+group*24+kt)*4096,bars+slot,4096);
    bulk(p.a[group][slot],a.uq+(rowgroup*96+group*24+kt)*2048,bars+slot,2048);
   }
  }
  
 }else{
  for(int kt=0;kt<24;kt++){
   int slot=kt%DS;
   wait_hint(bars+slot,(kt/DS)&1);
  #pragma unroll
  for(int kk=0;kk<64;kk+=32){
   uint32_t bs[4][2];
   #pragma unroll
    for(int n=0;n<4;n+=2){
    unsigned br=warp*32+n*8+lane%8+lane/16*8,bc=kk+lane/8%2*16,ba=__cvta_generic_to_shared(p.b[group][slot]+swizzle(br,bc));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(bs[n][0]),"=r"(bs[n][1]),"=r"(bs[n+1][0]),"=r"(bs[n+1][1]):"r"(ba));}
   #pragma unroll
   for(int rr=0;rr<2;rr++){
    unsigned ar=rr*16+lane%16,ac=kk+lane/16*16,aa=__cvta_generic_to_shared(p.a[group][slot]+swizzle(ar,ac));uint32_t x0,x1,x2,x3;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(x0),"=r"(x1),"=r"(x2),"=r"(x3):"r"(aa));
    if(kk==32&&rr==1){__syncwarp();if(!lane)asm volatile("mbarrier.arrive.shared.b64 _,[%0];"::"r"(smaddr(empty+slot)):"memory");}
    #pragma unroll
    for(int n=0;n<4;n++)mma8(d[rr][n],x0,x1,x2,x3,bs[n][0],bs[n][1]);}
  }

   
  }
 }
 __syncthreads();float*partial=(float*)memory;
 if(threadIdx.x<256){
 #pragma unroll
 for(int rr=0;rr<2;rr++)for(int n=0;n<4;n++)for(int i=0;i<4;i+=2){
  int r=rr*16+g+i/2*8,c=warp*32+n*8+t*2;
  float v0=d[rr][n][i],v1=d[rr][n][i+1];
  *reinterpret_cast<float2*>(partial+group*2048+(r*64+(c^((r&3)*8))))=make_float2(v0,v1);
 }

 }
 __syncthreads();
 for(int i=threadIdx.x*4;i<2048;i+=1536){
  int rr=i/64,cc=i%64,r=row+rr,c=col+cc;
  float sums[4]={0,0,0,0};
  #pragma unroll
  for(int split=0;split<4;split++){
   float4 four=*(const float4*)(partial+split*2048+(rr*64+(cc^((rr&3)*8))));
   float* p=(float*)&four;
   #pragma unroll
   for(int j=0;j<4;j++)sums[j]=__fadd_rn(sums[j],p[j]);
  }
  if(r<a.m){
   uint2 bits=earlyres[i/1536];const half* h=(const half*)&bits;uint2 packed;half* out=(half*)&packed;
   #pragma unroll
   for(int j=0;j<4;j+=2){
     half2 v=__hadd2(__floats2half2_rn(__fmul_rn(sums[j],scale),__fmul_rn(sums[j+1],scale)),*(const half2*)(h+j));
     if(a.deep&&a.map[r]>=0)v=__hadd2(v,((half2*)(&deepres[i/1536]))[j/2]);
     *(half2*)(out+j)=v;
   }
   *(uint2*)(a.out+r*2048+c)=packed;
  }
 }

}
__device__ void gm_preload(Args a,unsigned char*memory){
 const int tid=threadIdx.x;
 if(tid!=256)return;
 if(blockIdx.x<128){
  auto&p=*(GateWS8*)memory;
  int col=blockIdx.x%64*96;
 if(tid==256){for(int z=0;z<GS;z++){
  asm volatile("mbarrier.init.shared.b64 [%0],1;"::"r"(smaddr(p.full+z)):"memory");
  asm volatile("mbarrier.init.shared.b64 [%0],8;"::"r"(smaddr(p.empty+z)):"memory");
 }asm volatile("fence.mbarrier_init.release.cluster;":::"memory");}

  for(int step=0;step<2;step++){
   asm volatile("mbarrier.arrive.expect_tx.shared.b64 _,[%0],16384;"::"r"(smaddr(p.full+step)):"memory");
   bulk(p.bu[step],a.uw+(col/96*32+step)*12288,p.full+step,12288);
  }
 }
else{
  auto&p=*(KGTail*)memory;
  int col=(blockIdx.x-128+22)%42;
  if(col>=32)return;
 if(tid==256){
  #pragma unroll
  for(int i=0;i<2;i++){
   init_bar(p.full+i);
   asm volatile("mbarrier.init.shared.b64 [%0],8;"::"r"(smaddr(p.empty+i)):"memory");
  }
  asm volatile("fence.mbarrier_init.release.cluster;":::"memory");
 }

  for(int kt=0;kt<1;kt++){
   unsigned bar=smaddr(p.full+kt);
   asm volatile("mbarrier.arrive.expect_tx.shared.b64 _,[%0],28672;"::"r"(bar):"memory");
   for(int k=0;k<2;k++)bulk(p.w[kt][k],a.uw+((col*2+k)*32+kt)*12288,p.full+kt,12288);
  }
 }
}
static_assert(sizeof(GateWS8)<=98560 && sizeof(KGTail)<=98560 && sizeof(OPipe)<=98304);
__global__ __launch_bounds__(384,1) void text_complete(Args a,const __grid_constant__ CUtensorMap am){
 extern __shared__ __align__(128) unsigned char mem[];

 unsigned&saved=*(unsigned*)(mem+98432);
 if(!threadIdx.x){saved=++a.ready[400+blockIdx.x];}
 Rw r1=pre_norm(a.n1w);
 if(blockIdx.x<160 && threadIdx.x==256){
  auto&p=*(WSHead*)mem;auto*bars=(uint64_t*)(mem+98304);
  for(int z=0;z<HS;z++)init_bar(bars+z);
  asm volatile("fence.mbarrier_init.release.cluster;":::"memory");
  for(int z=0;z<HS;z++){expect_bar(bars+z);bulk(p.b[z],a.qw+((blockIdx.x%32)*32+z)*8192,bars+z,8192);}
 }
 __syncthreads();
 cudaTriggerProgrammaticLaunchCompletion();cudaGridDependencySynchronize();
 a.epoch=saved;
 if(threadIdx.x<256){
  stamp(a,0);rms(a,false,(float*)mem,r1);stamp(a,1);
 }
 __syncthreads();qkv_ws(a,mem);
 Rw r2={};
 if(threadIdx.x<256){stamp(a,2);stamp(a,3);
  attention(a,mem);stamp(a,4);r2=pre_norm(a.n2w);parallel_o(a,mem);stamp(a,5);}
 asm volatile("fence.proxy.async.shared::cta;":::"memory");
 __syncthreads();
 if(threadIdx.x>=256)gm_preload(a,mem);
 else {
  rms(a,true,(float*)mem,r2);stamp(a,6);
 }
 asm volatile("fence.proxy.async.shared::cta;":::"memory");__syncthreads();gate_balanced(a,mem,am);stamp(a,7);asm volatile("fence.proxy.async.shared::cta;":::"memory");__syncthreads();
 stamp(a,8);down_ws(a,mem);stamp(a,9);
}
std::map<const void*,CUtensorMap> gate_maps;
extern "C" int run_text(Args a,uint64_t stream){
 auto it=gate_maps.find(a.aq);if(it==gate_maps.end()){
  CUtensorMap map{};uint64_t dims[2]={2048,160},strides[1]={2048};uint32_t box[2]={64,64},steps[2]={1,1};
  auto err=cuTensorMapEncodeTiled(&map,CU_TENSOR_MAP_DATA_TYPE_UINT8,2,(void*)a.aq,dims,strides,box,steps,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_64B,CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);if(err)return int(err);
  it=gate_maps.emplace(a.aq,map).first;
 }

 auto e=cudaFuncSetAttribute(text_complete,cudaFuncAttributeMaxDynamicSharedMemorySize,98560);if(e)return e;
 cudaLaunchConfig_t cfg{};cfg.gridDim=170;cfg.blockDim=384;cfg.dynamicSmemBytes=98560;cfg.stream=(cudaStream_t)stream;
 cudaLaunchAttribute attr{};attr.id=cudaLaunchAttributeProgrammaticStreamSerialization;attr.val.programmaticStreamSerializationAllowed=1;cfg.attrs=&attr;cfg.numAttrs=1;return cudaLaunchKernelEx(&cfg,text_complete,a,it->second);
}

__global__ void silu_verify(uint16_t*out){int i=blockIdx.x*256+threadIdx.x;out[i]=__half_as_ushort(__float2half_rn(exact_fast_silu(__half2float(__ushort_as_half(i)))));}
extern "C" int verify_silu(uint16_t*out,uint64_t stream){silu_verify<<<256,256,0,(cudaStream_t)stream>>>(out);return cudaGetLastError();}
