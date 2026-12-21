#ifndef PERSIST
#define PERSIST 2
#endif
#include "common.cuh"
#ifndef DS
#define DS 4
#endif
#ifndef DP
#define DP DS
#endif
#include <cuda.h>
#include <unordered_map>
struct alignas(128) Maps {CUtensorMap x,s,q,qs;};
#ifndef GROUP
#define GROUP 4
#endif
#ifndef STAGES
#define STAGES 8
#endif
#ifndef PRELOAD
#define PRELOAD 4
#endif
#ifndef USE_PDL
#define USE_PDL 0
#endif
#ifndef SWIZZLED
#define SWIZZLED 0
#endif
__device__ __forceinline__ unsigned smaddr(const void*p){return __cvta_generic_to_shared(p);}
__device__ __forceinline__ void init_bar(uint64_t*p,int count){asm volatile("mbarrier.init.shared.b64 [%0], %1;"::"r"(smaddr(p)),"r"(count):"memory");}
__device__ __forceinline__ void arrive_bar(uint64_t*p){asm volatile("mbarrier.arrive.shared.b64 _, [%0];"::"r"(smaddr(p)):"memory");}
__device__ __forceinline__ void expect_bar(uint64_t*p,int bytes){asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;"::"r"(smaddr(p)),"r"(bytes):"memory");}
__device__ __forceinline__ void wait_bar(uint64_t*p,int phase){
 unsigned ok;
 do{asm volatile("{.reg .pred p; mbarrier.try_wait.parity.shared.b64 p, [%1], %2; selp.u32 %0,1,0,p;}" :"=r"(ok):"r"(smaddr(p)),"r"(phase):"memory");}while(!ok);
}
__device__ __forceinline__ void w4(uint64_t*p,int phase){unsigned ok;
 do{asm volatile("{.reg .pred p; mbarrier.try_wait.parity.shared.b64 p, [%1], %2, 256; selp.u32 %0,1,0,p;}" :"=r"(ok):"r"(smaddr(p)),"r"(phase):"memory");}while(!ok);}
__device__ __forceinline__ void bulk(void*d,const void*s,int bytes,uint64_t*bar){
 asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"::"r"(smaddr(d)),"l"(s),"r"(bytes),"r"(smaddr(bar)):"memory");
}
__device__ __forceinline__ void wait_warp(uint64_t*p,int phase){
 if((threadIdx.x&31)==0)wait_bar(p,phase);
 __syncwarp();
}
template<int U,int W,bool SHUFFLE=true> __device__ void end_up(Args a,int mb,int ub,const __nv_bfloat162* ubias,float (*accum)[4],float* act){
 const int tid=threadIdx.x,lane=tid%32,warp=tid/32,g=lane/4,t=lane%4; constexpr int UN=U/(W*8);
 const float scale=*a.ug;
 if constexpr(SHUFFLE){
  // A quantization group of 16 columns belongs to four lanes of one warp.
  // This removes the FP32 shared activation, its store conflicts and reread.
  #pragma unroll
  for(int j=0;j<UN;j+=2){
   int c0=warp*(U/W)+j*8+t*2;
   uint32_t bytes=0;
   #pragma unroll
   for(int half=0;half<2;half++){
    int row=g+half*8;
    __nv_bfloat162 y0=__hadd2(__floats2bfloat162_rn(__fmul_rn(accum[j+0][half*2],scale),__fmul_rn(accum[j+0][half*2+1],scale)),ubias[0]);
    float v0=gelu(__bfloat162float(y0.x));
    float v1=gelu(__bfloat162float(y0.y));
    __nv_bfloat162 y1=__hadd2(__floats2bfloat162_rn(__fmul_rn(accum[j+1][half*2],scale),__fmul_rn(accum[j+1][half*2+1],scale)),ubias[1]);
    float v2=gelu(__bfloat162float(y1.x));
    float v3=gelu(__bfloat162float(y1.y));
    float am=fmaxf(fmaxf(fabsf(v0),fabsf(v1)),fmaxf(fabsf(v2),fabsf(v3)));
    am=fmaxf(am,__shfl_xor_sync(0xffffffff,am,1,4));
    am=fmaxf(am,__shfl_xor_sync(0xffffffff,am,2,4));
    __nv_fp8_e4m3 sf(fminf(__fmul_rn(am,1.f/6.f),448.f));
    float denom=(float)sf;denom=denom==0.f?1.f:denom;ScaledQuant quant(denom);float inv_scale=__fdividef(1.f,denom);
    int kt=(ub+c0)/64;
    int tile=((mb/16*12+kt/32*4+kt%4)*8+(kt%32)/4);
    uint8_t q0=fp4_pair(corrected_div(v0,denom,inv_scale),corrected_div(v1,denom,inv_scale));
    uint8_t q1=fp4_pair(corrected_div(v2,denom,inv_scale),corrected_div(v3,denom,inv_scale));
    bytes |= (uint32_t(q0)|(uint32_t(q1)<<8))<<(half*16);
    if(t==0)a.q[tile*576+512+row*4+(c0%64)/16]=sf.__x;
   }
   int kt=(ub+c0)/64,offset=(warp%4)*8;
   int tile=((mb/16*12+kt/32*4+kt%4)*8+(kt%32)/4);
   unsigned r1=__shfl_xor_sync(0xffffffff,bytes,1);
   unsigned pair=__byte_perm(bytes,r1,t&1?0x3715:0x6240);
   unsigned r2=__shfl_xor_sync(0xffffffff,pair,2);
   unsigned word=__byte_perm(pair,r2,t&2?0x3276:0x5410);
   auto dst=a.q+tile*576+(g+(t/2)*8)*32+(offset^((g&4)*4))+(t%2)*4;
   *reinterpret_cast<uint32_t*>(dst)=word;

  }
 }
}

struct alignas(128) UpTma {
 uint8_t activation_data[24][576];
 uint8_t packed[STAGES][GROUP][4608];
 uint8_t pad[2560];
 uint64_t full[STAGES],empty[STAGES],activation[4];
};
__device__ void issue_up(Args a,UpTma&p,int nb,int group){
 int slot=group%STAGES;
 wait_bar(&p.empty[slot],1^((group/STAGES)&1));
 expect_bar(&p.full[slot],GROUP*4608);
 bulk(p.packed[slot],a.uw+((nb/128)*24+group*GROUP)*4608,GROUP*4608,&p.full[slot]);
}
__device__ void consume_up(Args a,UpTma&p,int task,const __nv_bfloat162* ubias){
 int tid=threadIdx.x,lane=tid%32,warp=tid/32,g=lane/4,t=lane%4;
 int mb=task/48*16,nb=task%48*128;

 float acc[2][4]={};
 #pragma unroll 24
 for(int kt=0;kt<24;kt++){
  int group=kt/GROUP,sub=kt%GROUP,slot=group%STAGES;
  if(kt%6==0)wait_bar(&p.activation[kt/6],0);
  if(sub==0)wait_bar(&p.full[slot],(group/STAGES)&1);
  unsigned ar=lane%16,ac=(lane/16)*16^((ar&4)*4),addr=smaddr(p.activation_data[kt]+ar*32+ac);
  uint32_t a0,a1,a2,a3;
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(a0),"=r"(a1),"=r"(a2),"=r"(a3):"r"(addr));
  uint32_t sa=ld32((p.activation_data[kt]+512)+(g+(t%2)*8)*4),b0[2],b1[2],bs[2];
  unsigned br=warp*16+(lane/16)*8+lane%8,bc=((lane/8)%2)*16;
  if constexpr(SWIZZLED)bc^=((br&4)*4);
  unsigned ba=smaddr(p.packed[slot][sub]+br*32+bc);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(b0[0]),"=r"(b1[0]),"=r"(b0[1]),"=r"(b1[1]):"r"(ba));
  bs[0]=ld32(p.packed[slot][sub]+4096+(warp*16+g)*4);
  bs[1]=ld32(p.packed[slot][sub]+4096+(warp*16+8+g)*4);
  __syncwarp();if(lane==0&&sub==GROUP-1)arrive_bar(&p.empty[slot]);
  #pragma unroll
  for(int j=0;j<2;j++)mma4(acc[j],a0,a1,a2,a3,b0[j],b1[j],sa,bs[j]);
 }
 end_up<128,8>(a,mb,nb,ubias,acc,nullptr);
}
struct alignas(128) DownWeights {
 uint8_t packed[PERSIST][8][1152];uint64_t full[DS],empty[DS],af[12];
};
struct alignas(128) DownTma {
 uint8_t late_weights[DS][8][1152];
 uint8_t activation_data[8][8][576];
};
static_assert(offsetof(UpTma,full)>=sizeof(DownTma));
__device__ __forceinline__ uint8_t* dwslot(DownTma&p,DownWeights&e,int slot){return slot<PERSIST?&e.packed[slot][0][0]:&p.late_weights[slot-PERSIST][0][0];}
__device__ void issue_down(Args a,DownTma&p,DownWeights&e,int task,int batch){
 if(batch>=6&&batch<10)return;int ord=batch-((batch>=10)?4:0),slot=ord%DS;
 if(ord>=DS)wait_bar(&e.empty[slot],1^((ord/DS)&1));expect_bar(&e.full[slot],9216);
 bulk(dwslot(p,e,slot),a.dw+((task%48)*12+batch)*9216,9216,&e.full[slot]);
}
__device__ void issue_down_act(Args a,DownTma&p,DownWeights&e,int task,int batch,int epoch){
 if(batch%4==0){cuda::atomic_ref<int,cuda::thread_scope_device>ready(a.ready[320+(task/48*3+batch/4)*16]);while(ready.load(cuda::memory_order_acquire)<16*epoch)__nanosleep(32);}

 if(batch==8)w4(&e.af[3],0);
 int slot=batch%8;
 expect_bar(&e.af[batch/4],4608*4);
 bulk(p.activation_data[slot],a.q+((task/48)*12+batch)*4608,4608*4,&e.af[batch/4]);
}
struct RegDown {uint4 w[4][2],sf[4];};
__device__ __forceinline__ void predown_reg(Args a,int task,RegDown&rd){
 const int lane=threadIdx.x%32,w=threadIdx.x/32;
 #pragma unroll
 for(int i=0;i<4;i++){
  auto*p=a.dw+((task%48)*12+i+6)*9216+w*1152;
  #pragma unroll
  for(int h=0;h<2;h++){
   uint4& v=rd.w[i][h];
   asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p+lane*16+512*h):"memory");
  }
  uint4&q=rd.sf[i];
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(q.x),"=r"(q.y),"=r"(q.z),"=r"(q.w):"l"(p+1024+lane/4*16):"memory");
 }
}
__device__ void consume_down(const RegDown& rd,Args a,DownTma&p,DownWeights&e,int task){
 int tid=threadIdx.x,lane=tid%32,warp=tid/32,g=lane/4,t=lane%4,mb=task/48*16,nb=task%48*32;
 float total[2]={};
 int output_row=mb+tid/16,output_col=nb+(tid%16)*2;
 uint32_t residual_bits=0,bias_bits;
 asm volatile("ld.global.u32 %0,[%1];":"=r"(bias_bits):"l"(a.db+output_col):"memory");
 if(output_row<M)asm volatile("ld.global.u32 %0,[%1];":"=r"(residual_bits):"l"(a.residual+output_row*N+output_col):"memory");
 float down_scale;asm volatile("ld.global.f32 %0,[%1];":"=f"(down_scale):"l"(a.dg):"memory");
 #pragma unroll 3
 for(int round=0;round<3;round++){
  float acc[4][4]={};
  #pragma unroll
  for(int kk=0;kk<4;kk++){
   int kt=(round*8+warp)*4+kk,batch=round*4+kk,ord=batch-(batch>=10?4:0),slot=ord%DS;bool rd_now=batch>=6&&batch<10;
   if(kk%4==0)w4(&e.af[batch/4],0);
   if(!rd_now)w4(&e.full[slot],(ord/DS)&1);
   unsigned ar=lane%16,ac=(lane/16)*16^((ar&4)*4),addr=smaddr(p.activation_data[batch%8][warp]+ar*32+ac);
   uint32_t a0,a1,a2,a3,b0[4],b1[4],bs[4];
   asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(a0),"=r"(a1),"=r"(a2),"=r"(a3):"r"(addr));
   uint32_t sa=ld32((p.activation_data[batch%8][warp]+512)+(g+(t%2)*8)*4);
   if(!rd_now){
   #pragma unroll
   for(int h=0;h<2;h++){
    unsigned br=h*16+lane/16*8+lane%8,bc=((lane/8)%2)*16^((br&4)*4),ba=smaddr((dwslot(p,e,slot)+warp*1152)+br*32+bc);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(b0[h*2]),"=r"(b1[h*2]),"=r"(b0[h*2+1]),"=r"(b1[h*2+1]):"r"(ba));
   }
   #pragma unroll
   for(int j=0;j<4;j++)bs[j]=ld32((dwslot(p,e,slot)+warp*1152)+1024+(j*8+g)*4);
   if(ord+DS<8){asm volatile("fence.proxy.async.shared::cta;":::"memory");__syncwarp();if(!lane)arrive_bar(&e.empty[slot]);}
   }else{
    int i=batch-6;
    #pragma unroll
    for(int h=0;h<2;h++){
     uint4 v=rd.w[i][h];b0[2*h]=v.x;b1[2*h]=v.y;b0[2*h+1]=v.z;b1[2*h+1]=v.w;
    }
    uint4 q=rd.sf[i];bs[0]=q.x;bs[1]=q.y;bs[2]=q.z;bs[3]=q.w;
   }
   #pragma unroll
   for(int j=0;j<4;j++)mma4(acc[j],a0,a1,a2,a3,b0[j],b1[j],sa,bs[j]);
  }

  __syncwarp();
  auto part=[&](int w,int row,int col){
   return reinterpret_cast<float*>(p.activation_data[(min(round,1))*4+row/4][w])+(row%4)*32+(col^((row&3)*8));
  };
  #pragma unroll
  for(int j=0;j<4;j++){
   int col=j*8+t*2;
   *reinterpret_cast<float2*>(part(warp,g,col))=make_float2(acc[j][0],acc[j][1]);
   *reinterpret_cast<float2*>(part(warp,g+8,col))=make_float2(acc[j][2],acc[j][3]);
  }
  asm volatile("bar.sync 1,256;":::"memory");
  #pragma unroll
  for(int w=0;w<8;w++){
   float2 pair=*reinterpret_cast<float2*>(part(w,tid/16,tid%16*2));
   total[0]=__fadd_rn(total[0],pair.x);
   total[1]=__fadd_rn(total[1],pair.y);
  }
  if(round==0){
   asm volatile("fence.proxy.async.shared::cta;":::"memory");__syncwarp();if(!lane)arrive_bar(&e.af[3]);
  }
  if(round==1)asm volatile("bar.sync 1,256;":::"memory");
 }
 if(output_row<M){
  __nv_bfloat162 pair=__floats2bfloat162_rn(__fmul_rn(total[0],down_scale),__fmul_rn(total[1],down_scale));
  pair=__hadd2(pair,*reinterpret_cast<__nv_bfloat162*>(&bias_bits));
  *reinterpret_cast<__nv_bfloat162*>(a.out+output_row*N+output_col)=__hadd2(pair,*reinterpret_cast<__nv_bfloat162*>(&residual_bits));
 }
}

__device__ float sum128_half(float v,float* scratch){
 const int tid=threadIdx.x%128,lane=tid%32,warp=tid/32;
 #pragma unroll
 for(int d=16;d;d/=2)v=__fadd_rn(v,__shfl_xor_sync(0xffffffff,v,d));
 if(lane==0)scratch[warp]=v;asm volatile("bar.sync %0, 128;"::"r"(2+threadIdx.x/128):"memory");
 float4 sums=*(float4*)scratch;
 return __fadd_rn(__fadd_rn(sums.x,sums.z),__fadd_rn(sums.y,sums.w));
}
template<bool DEBUG=false>__device__ void packed_norm_row_half(Args a,int row,float*scratch){
 if(row>=PM)return;
 const int tid=threadIdx.x%128;auto*x=const_cast<uint8_t*>(a.x);auto*s=const_cast<uint8_t*>(a.xs);
 if(row>=M){
  if(row<PM)for(int i=tid;i<K/2;i+=128)x[(row/16*24+i/32)*576+(row%16)*32+i%32]=0;
  if(tid<K/16)x[(row/16*24+tid/4)*576+512+(row%16)*4+tid%4]=0;
  return;
 }
 float values[16],centered[16],sum;
 uint4 lo=*reinterpret_cast<const uint4*>(a.residual+row*K+tid*8);
 uint4 hi=make_uint4(0,0,0,0);if(tid<64)hi=*reinterpret_cast<const uint4*>(a.residual+row*K+tid*8+1024);
 uint32_t words[8]={lo.x,lo.y,lo.z,lo.w,hi.x,hi.y,hi.z,hi.w};
 #pragma unroll
 for(int j=0;j<16;j++)values[j]=__uint_as_float((words[j/2]>>(16*(j%2)))<<16);
 sum=values[0];
 #pragma unroll
 for(int j=1;j<16;j++)sum=__fadd_rn(sum,values[j]);
 float mean=full_div(sum128_half(sum,scratch));
 float vv[16];
 #pragma unroll
 for(int j=0;j<16;j++){int col=tid*8+j%8+(j/8)*1024;centered[j]=__fsub_rn(values[j],mean);vv[j]=col<K?__fmul_rn(centered[j],centered[j]):0;}
 sum=vv[0];
 #pragma unroll
 for(int j=1;j<16;j++)sum=__fadd_rn(sum,vv[j]);
 float inv=triton_rsqrt(__fadd_rn(full_div(sum128_half(sum,scratch+4)),1.e-5f));
 #pragma unroll
 for(int half=0;half<2;half++){
  float y[8],am=0;
  #pragma unroll
  for(int j=0;j<8;j++){y[j]=__fmul_rn(centered[half*8+j],inv);am=fmaxf(am,fabsf(y[j]));}
  am=fmaxf(am,__shfl_xor_sync(0xffffffff,am,1));
  __nv_fp8_e4m3 sf(fminf(__fmul_rn(am,1.f/6.f),448.f));float denom=(float)sf;denom=denom==0?1.f:denom;ScaledQuant quant(denom);
  int col=tid*8+half*1024;
  uint32_t packed=0;float inv_scale=__fdividef(1.f,denom);
  #pragma unroll
  for(int j=0;j<4;j++)packed|=uint32_t(fp4_pair(corrected_div(y[2*j],denom,inv_scale),corrected_div(y[2*j+1],denom,inv_scale)))<<(8*j);
  if(col<K){
   *reinterpret_cast<uint32_t*>(x+(row/16*24+col/64)*576+(row%16)*32+((col%64)/2^((row&4)*4)))=packed;
   if(tid%2==0)x[(row/16*24+col/64)*576+512+(row%16)*4+(col%64)/16]=sf.__x;
   if constexpr(DEBUG)for(int j=0;j<8;j++)a.partial[row*K+col+j]=y[j];
  }
 }
}

__global__ void tma_ffn(Args a){
 __shared__ union {UpTma up;DownTma down;}s;
 __shared__ DownWeights e;
 __shared__ __align__(16) float scratch[16];

 __shared__ int seen;
 int tid=threadIdx.x,task=blockIdx.x;
 int lead=blockIdx.x<26?9:9;
 __nv_bfloat162 ubias[2];RegDown rd;

 if(tid<256&&task<144)predown_reg(a,task,rd);
 if(task<144){
  if(tid==256){for(int i=0;i<DS;i++){init_bar(&e.full[i],1);init_bar(&e.empty[i],8);}for(int i=0;i<3;i++)init_bar(&e.af[i],1);init_bar(&e.af[3],8);for(int b=0;b<4;b++)init_bar(&s.up.activation[b],1);for(int i=0;i<STAGES;i++){init_bar(&s.up.full[i],1);init_bar(&s.up.empty[i],8);}asm volatile("fence.proxy.async.shared::cta;":::"memory");}
 }
 __syncthreads();
 if constexpr(USE_PDL)cudaTriggerProgrammaticLaunchCompletion();
 if(tid<256){
 if(tid<256 && task<144){
    int c=task%48*128+(tid/32)*16+tid%4*2;
    asm volatile("ld.global.u32 %0,[%1];":"=r"(*(uint32_t*)(&ubias[0])):"l"(a.ub+c):"memory");
    asm volatile("ld.global.u32 %0,[%1];":"=r"(*(uint32_t*)(&ubias[1])):"l"(a.ub+c+8):"memory");
 }
  if constexpr(USE_PDL)cudaGridDependencySynchronize();


  if(blockIdx.x<24){
   packed_norm_row_half(a,blockIdx.x*2+tid/128,scratch+8*(tid/128));
   asm volatile("fence.proxy.async.global;":::"memory");
   asm volatile("bar.sync 1,256;":::"memory");
   if(tid==128){asm volatile("fence.acq_rel.gpu; red.relaxed.gpu.global.add.s32 [%0], %1;"::"l"(a.ready+32+blockIdx.x/8),"r"(2):"memory");}
  }

 }else if(tid==256&&task<144){
  for(int k=0;k<lead;k++)issue_up(a,s.up,task%48*128,k);
  for(int k=0;k<PERSIST;k++)issue_down(a,s.down,e,task,k);
 }
 int epoch=0;if(tid==256&&task<144){if constexpr(USE_PDL)cudaGridDependencySynchronize();epoch=++a.ready[128+task];}
 if(task<144){
  if(tid<256){

   consume_up(a,s.up,task,ubias);
   asm volatile("fence.proxy.async.global;":::"memory");

  }else if(tid==256){
   cuda::atomic_ref<int,cuda::thread_scope_device>ready(a.ready[32+task/48]);while(ready.load(cuda::memory_order_acquire)<16*epoch)__nanosleep(32);
   int mb=task/48*16;
   expect_bar(&s.up.activation[0],3456);
   bulk(s.up.activation_data[0],a.x+(task/48)*24*576+0,3456,&s.up.activation[0]);
   expect_bar(&s.up.activation[1],3456);
   bulk(s.up.activation_data[6],a.x+(task/48)*24*576+3456,3456,&s.up.activation[1]);
   expect_bar(&s.up.activation[2],3456);
   bulk(s.up.activation_data[12],a.x+(task/48)*24*576+6912,3456,&s.up.activation[2]);
   expect_bar(&s.up.activation[3],3456);
   bulk(s.up.activation_data[18],a.x+(task/48)*24*576+10368,3456,&s.up.activation[3]);
   for(int k=lead;k<24/GROUP;k++)issue_up(a,s.up,task%48*128,k);
   seen=epoch;
   wait_bar(&s.up.empty[2],1);
   for(int batch=0;batch<4;batch++)issue_down(a,s.down,e,task,batch);
  }
  __syncthreads();
  if(tid==128){asm volatile("fence.acq_rel.gpu; red.relaxed.gpu.global.add.s32 [%0], %1;"::"l"(a.ready+320+(task/48*3+task%48/16)*16),"r"(1):"memory");}
  __syncthreads();
  if(tid<256){consume_down(rd,a,s.down,e,task);}
  else if(tid==256){
   issue_down(a,s.down,e,task,4);
   issue_down(a,s.down,e,task,5);
   issue_down(a,s.down,e,task,6);
   issue_down(a,s.down,e,task,7);
   issue_down(a,s.down,e,task,8);
   issue_down(a,s.down,e,task,9);
   issue_down(a,s.down,e,task,10);
   issue_down(a,s.down,e,task,11);
  }else if(tid==288){
   if constexpr(USE_PDL)cudaGridDependencySynchronize();
   int rev=seen;
   issue_down_act(a,s.down,e,task,0,rev);
   issue_down_act(a,s.down,e,task,4,rev);
   issue_down_act(a,s.down,e,task,8,rev);
  }
 }
}
extern "C" int run_down48(Args a,uint64_t stream){
 cudaLaunchConfig_t c{};c.gridDim=170;c.blockDim=320;c.stream=(cudaStream_t)stream;
 cudaLaunchAttribute attr{};attr.id=cudaLaunchAttributeProgrammaticStreamSerialization;attr.val.programmaticStreamSerializationAllowed=1;
 if constexpr(USE_PDL){c.attrs=&attr;c.numAttrs=1;}
 return cudaLaunchKernelEx(&c,tma_ffn,a);
}
