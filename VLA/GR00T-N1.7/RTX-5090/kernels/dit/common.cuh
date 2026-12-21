#include "scaled_quant.cuh"
// Native SM120a NVFP4 Up -> BF16/bias -> FP32 GELU -> NVFP4 -> Down partial.
// PTX operand mapping follows NVIDIA PTX ISA warp-level mma documentation.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_pipeline_primitives.h>
#include <stdint.h>
#include <math.h>
__device__ __forceinline__ int sfidx(int r,int c,int cols){
 return ((r/128)*((cols+3)/4)+c/4)*512+(r%32)*16+((r%128)/32)*4+c%4;
}
__device__ __forceinline__ void mma4(float* d,uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,uint32_t b0,uint32_t b1,uint32_t sa,uint32_t sb){
 asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};"
 : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
 : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"r"(sa),"r"(sb));
}
__device__ __forceinline__ uint32_t ld32(const uint8_t* p){return *(const uint32_t*)p;}
__device__ __forceinline__ float bf(float x){return __bfloat162float(__float2bfloat16_rn(x));}
__device__ __forceinline__ float gelu(float x){
 const float k=0.7978845608028654f;
 return 0.5f*x*(1.f+tanhf(k*(x+0.044715f*x*x*x)));
}
__device__ __forceinline__ uint8_t enc4(float x){
 float a=fabsf(x);uint8_t c=0;
 if(a>0.25f)c=1;if(a>=0.75f)c=2;if(a>1.25f)c=3;if(a>=1.75f)c=4;
 if(a>2.5f)c=5;if(a>=3.5f)c=6;if(a>5.f)c=7;
 return c|((__float_as_uint(x)>>28)&8);
}
template<int U>
__device__ __forceinline__ int actidx(int row,int col){
 return row*U+(col^((col>>4)&31)^(((row&3)<<3)|((row>>2)&1)));
}

#include <cuda/atomic>
struct Args {
 const uint8_t *x,*xs,*uw,*us,*dw,*ds;
 const float *ug,*dg;
 const __nv_bfloat16 *ub,*db,*residual;
 uint8_t *q,*s;
 float *partial;
 __nv_bfloat16 *out;
 int *ready,*smids;
};
constexpr int M=41,PM=48,K=1536,H=6144,N=1536;

__device__ __forceinline__ float full_div(float x){float y;asm("div.full.f32 %0,%1,%2;":"=f"(y):"f"(x),"f"(1536.f));return y;}
__device__ __forceinline__ float triton_rsqrt(float x){float y;asm("rsqrt.approx.ftz.f32 %0,%1;":"=f"(y):"f"(x));return y;}
__device__ float sum128(float v,float* scratch){
 const int tid=threadIdx.x,lane=tid%32,warp=tid/32;
 #pragma unroll
 for(int d=16;d;d/=2)v=__fadd_rn(v,__shfl_xor_sync(0xffffffff,v,d));
 if(lane==0)scratch[warp]=v;asm volatile("bar.sync 1, 256;" ::: "memory");
 if(warp==0){v=lane<4?scratch[lane]:0;v=__fadd_rn(v,__shfl_xor_sync(0xffffffff,v,2));v=__fadd_rn(v,__shfl_xor_sync(0xffffffff,v,1));if(lane==0)scratch[0]=v;}
 asm volatile("bar.sync 1, 256;" ::: "memory");return scratch[0];
}
template<bool DEBUG=false>__device__ void packed_norm_row_wide(Args a,int row,float*scratch){
 if(row>=PM)return;
 const int tid=threadIdx.x%128;auto*x=const_cast<uint8_t*>(a.x);auto*s=const_cast<uint8_t*>(a.xs);
 if(row>=M){
  if(row<PM&&threadIdx.x<128)for(int i=tid;i<K/2;i+=128)x[((i/32)*PM+row)*32+i%32]=0;
  if(tid<K/16&&threadIdx.x<128)s[((tid/4)*PM+row)*4+tid%4]=0;
  return;
 }
 float values[16],centered[16],sum;
 #pragma unroll
 for(int j=0;j<16;j++){int col=tid*8+j%8+(j/8)*1024;values[j]=col<K?__bfloat162float(a.residual[row*K+col]):0;}
 sum=values[0];
 #pragma unroll
 for(int j=1;j<16;j++)sum=__fadd_rn(sum,values[j]);
 float mean=full_div(sum128(sum,scratch));asm volatile("bar.sync 1, 256;" ::: "memory");
 float vv[16];
 #pragma unroll
 for(int j=0;j<16;j++){int col=tid*8+j%8+(j/8)*1024;centered[j]=__fsub_rn(values[j],mean);vv[j]=col<K?__fmul_rn(centered[j],centered[j]):0;}
 sum=vv[0];
 #pragma unroll
 for(int j=1;j<16;j++)sum=__fadd_rn(sum,vv[j]);
 float inv=triton_rsqrt(__fadd_rn(full_div(sum128(sum,scratch)),1.e-5f));
 #pragma unroll
 for(int half=0;half<2;half++){
  float y[8],am=0;
  #pragma unroll
  for(int j=0;j<8;j++){y[j]=__fmul_rn(centered[half*8+j],inv);am=fmaxf(am,fabsf(y[j]));}
  am=fmaxf(am,__shfl_xor_sync(0xffffffff,am,1));
  __nv_fp8_e4m3 sf(fminf(__fmul_rn(am,1.f/6.f),448.f));float denom=(float)sf;denom=denom==0?1.f:denom;ScaledQuant quant(denom);
  int col=tid*8+half*1024;
  uint32_t packed=0;
  #pragma unroll
  for(int j=0;j<8;j++)packed|=uint32_t(quant(y[j]))<<(4*j);
  if(col<K&&threadIdx.x<128){
   *reinterpret_cast<uint32_t*>(x+((col/64)*PM+row)*32+((col%64)/2^((row&4)*4)))=packed;
   if(tid%2==0)s[((col/64)*PM+row)*4+(col%64)/16]=sf.__x;
   if constexpr(DEBUG)for(int j=0;j<8;j++)a.partial[row*K+col+j]=y[j];
  }
 }
}

__device__ __forceinline__ float corrected_div(float x,float d,float inv){float q=__fmul_rn(x,inv);float rem=__fmaf_rn(-q,d,x);return copysignf(__fmaf_rn(rem,inv,q),x);}
__device__ __forceinline__ uint8_t fp4_pair(float x,float y){unsigned short result;asm("{.reg .b8 t;cvt.rn.satfinite.e2m1x2.f32 t,%2,%1;mov.b16 %0,{t,0};}":"=h"(result):"f"(x),"f"(y));return uint8_t(result);}
template<int U,int W,bool SHUFFLE=true> __device__ void finish_wide(Args a,int mb,int ub,float (*accum)[4],float* act){
 const int tid=threadIdx.x,lane=tid%32,warp=tid/32,g=lane/4,t=lane%4; constexpr int UN=U/(W*8);
 const float scale=*a.ug;
 if constexpr(SHUFFLE){
  // A quantization group of 16 columns belongs to four lanes of one warp.
  // This removes the FP32 shared activation, its store conflicts and reread.
  #pragma unroll
  for(int j=0;j<UN;j+=2){
   int c0=warp*(U/W)+j*8+t*2;
   #pragma unroll
   for(int half=0;half<2;half++){
    int row=g+half*8;
    float v0=gelu(bf(bf(__fmul_rn(accum[j][half*2],scale))+__bfloat162float(a.ub[ub+c0])));
    float v1=gelu(bf(bf(__fmul_rn(accum[j][half*2+1],scale))+__bfloat162float(a.ub[ub+c0+1])));
    float v2=gelu(bf(bf(__fmul_rn(accum[j+1][half*2],scale))+__bfloat162float(a.ub[ub+c0+8])));
    float v3=gelu(bf(bf(__fmul_rn(accum[j+1][half*2+1],scale))+__bfloat162float(a.ub[ub+c0+9])));
    float am=fmaxf(fmaxf(fabsf(v0),fabsf(v1)),fmaxf(fabsf(v2),fabsf(v3)));
    am=fmaxf(am,__shfl_xor_sync(0xffffffff,am,1,4));
    am=fmaxf(am,__shfl_xor_sync(0xffffffff,am,2,4));
    __nv_fp8_e4m3 sf(fminf(__fmul_rn(am,1.f/6.f),448.f));
    float denom=(float)sf;denom=denom==0.f?1.f:denom;ScaledQuant quant(denom);float inv_scale=__fdividef(1.f,denom);
    int kt=(ub+c0)/64,offset=(c0%64)/2;
    int tile=((mb/16*12+kt/32*4+kt%4)*8+(kt%32)/4);int base=tile*576+row*32;
    a.q[base+(offset^((row&4)*4))]=fp4_pair(corrected_div(v0,denom,inv_scale),corrected_div(v1,denom,inv_scale));
    a.q[base+((offset+4)^((row&4)*4))]=fp4_pair(corrected_div(v2,denom,inv_scale),corrected_div(v3,denom,inv_scale));
    if(t==0)a.q[tile*576+512+row*4+(c0%64)/16]=sf.__x;
   }
  }
 }else{
  #pragma unroll
  for(int j=0;j<UN;j++){
   int col=warp*8+j*32+t*2;
   act[actidx<U>(g,col)]=gelu(bf(bf(__fmul_rn(accum[j][0],scale))+__bfloat162float(a.ub[ub+col])));
   act[actidx<U>(g,col+1)]=gelu(bf(bf(__fmul_rn(accum[j][1],scale))+__bfloat162float(a.ub[ub+col+1])));
   act[actidx<U>(g+8,col)]=gelu(bf(bf(__fmul_rn(accum[j][2],scale))+__bfloat162float(a.ub[ub+col])));
   act[actidx<U>(g+8,col+1)]=gelu(bf(bf(__fmul_rn(accum[j][3],scale))+__bfloat162float(a.ub[ub+col+1])));
  }
  asm volatile("bar.sync 1, 256;" ::: "memory");
  for(int group=tid;group<U;group+=128){
   int row=group/(U/16),cg=group%(U/16);float vals[16],am=0;
   #pragma unroll
   for(int z=0;z<16;z++){vals[z]=act[actidx<U>(row,cg*16+z)];am=fmaxf(am,fabsf(vals[z]));}
   __nv_fp8_e4m3 sf(fminf(__fmul_rn(am,1.f/6.f),448.f));
   float denom=(float)sf;denom=denom==0.f?1.f:denom;ScaledQuant quant(denom);float inv_scale=__fdividef(1.f,denom);
   int kt=(ub+cg*16)/64;
   a.s[(kt*PM+mb+row)*4+cg%4]=sf.__x;
   #pragma unroll
   for(int z=0;z<8;z++)a.q[(kt*PM+mb+row)*32+(((cg%4)*8+z)^((row&4)*4))]=quant(vals[z*2])|(quant(vals[z*2+1])<<4);
  }
 }
}


template<int NW,int S>struct WarpPipe {
 uint8_t w[S][NW*32],ws[S][NW*4],a[S][512],as[S][64];
};


template<int D,int W=4>struct DownStorage{WarpPipe<D,4> pipe[W];float part[W][16*D];};
template<int D>__device__ void load_down_warp(WarpPipe<D,4>&p,int slot,int kt,Args a,int mb,int nb){
 int lane=threadIdx.x%32;
 for(int i=lane;i<D*2;i+=32)__pipeline_memcpy_async(p.w[slot]+(i/2)*32+((i%2)*16^(((i/2)&4)*4)),a.dw+(kt*N+nb)*32+i*16,16);
 if(lane<D/4)__pipeline_memcpy_async(p.ws[slot]+lane*16,a.ds+(kt*N+nb)*4+lane*16,16);
 __pipeline_memcpy_async(p.a[slot]+lane*16,a.q+(kt*PM+mb)*32+lane*16,16);
 if(lane<4)__pipeline_memcpy_async(p.as[slot]+lane*16,a.s+(kt*PM+mb)*4+lane*16,16);
 __pipeline_commit();
}
struct alignas(16) EarlyDown{uint8_t w[8][1024],s[8][128];};
__device__ void early_weight(Args a,int task,EarlyDown&e){
 int lane=threadIdx.x%32,warp=threadIdx.x/32,nb=task%48*32,kt=warp*4;
 for(int i=lane;i<64;i+=32)__pipeline_memcpy_async(e.w[warp]+i/2*32+(i%2*16^((i/2&4)*4)),a.dw+(kt*N+nb)*32+i*16,16);
 if(lane<8)__pipeline_memcpy_async(e.s[warp]+lane*16,a.ds+(kt*N+nb)*4+lane*16,16);
 __pipeline_commit();
}
template<int D,int W=4>__device__ void prefetched_down(Args a,int task,DownStorage<D,W>&storage,EarlyDown&e){
 const int lane=threadIdx.x%32,warp=threadIdx.x/32,g=lane/4,t=lane%4;
 const int mb=task/(N/D)*16,nb=task%(N/D)*D;
 auto&p=storage.pipe[warp];constexpr int J=D/8;
 constexpr int R=16*D/(W*32);float total[R]={};
 #pragma unroll
 for(int kk=0;kk<4;kk++){
  if(kk)load_down_warp(p,kk,warp*4+kk,a,mb,nb);
  else{
   __pipeline_memcpy_async(p.a[0]+lane*16,a.q+(warp*4*PM+mb)*32+lane*16,16);
   if(lane<4)__pipeline_memcpy_async(p.as[0]+lane*16,a.s+(warp*4*PM+mb)*4+lane*16,16);
   __pipeline_commit();
  }
 }
 #pragma unroll 1
 for(int round=0;round<24/W;round++){
  float acc[J][4]={};
  #pragma unroll
  for(int kk=0;kk<4;kk++){
   if(kk<3)__pipeline_wait_prior(3-kk);else __pipeline_wait_prior(0);
   __syncwarp();const uint8_t*ap=p.a[kk]+g*32;
   int al=t*4^((g&4)*4),ah=(t*4+16)^((g&4)*4);
   uint32_t a0,a1,a2,a3,sa=ld32(p.as[kk]+(g+(t%2)*8)*4);
   unsigned ar=lane%16,ac=(lane/16)*16^((ar&4)*4),addr=__cvta_generic_to_shared(p.a[kk]+ar*32+ac);
   asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(a0),"=r"(a1),"=r"(a2),"=r"(a3):"r"(addr));
   #pragma unroll
   for(int j=0;j<J;j++){
    int nr=j*8+g;const uint8_t*weight=round==0&&kk==0?e.w[warp]:p.w[kk];const uint8_t*sf=round==0&&kk==0?e.s[warp]:p.ws[kk];
    unsigned br=j*8+lane%8,bc=((lane/8)%2)*16^((br&4)*4),addr=__cvta_generic_to_shared(weight+br*32+bc);
    uint32_t b0,b1;asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];":"=r"(b0),"=r"(b1):"r"(addr));
    mma4(acc[j],a0,a1,a2,a3,b0,b1,sa,ld32(sf+nr*4));
   }
  }
  __syncwarp();
  if(round+1<24/W){
   #pragma unroll
   for(int kk=0;kk<4;kk++)load_down_warp(p,kk,((round+1)*W+warp)*4+kk,a,mb,nb);
  }
  #pragma unroll
  for(int j=0;j<J;j++){
   int col=j*8+t*2;
   *reinterpret_cast<float2*>(&storage.part[warp][g*D+col])=make_float2(acc[j][0],acc[j][1]);
   *reinterpret_cast<float2*>(&storage.part[warp][(g+8)*D+col])=make_float2(acc[j][2],acc[j][3]);
  }
  asm volatile("bar.sync 1, 256;" ::: "memory");
  #pragma unroll
  for(int w=0;w<W;w++){
   #pragma unroll
   for(int z=0;z<R;z++)total[z]=__fadd_rn(total[z],storage.part[w][threadIdx.x*R+z]);
  }

  asm volatile("bar.sync 1, 256;" ::: "memory");
 }
 float scale=*a.dg;
 #pragma unroll
 for(int z=0;z<R;z++){
  int flat=threadIdx.x*R+z,row=mb+flat/D,col=nb+flat%D;
  if(row<M){float v=bf(__fmul_rn(total[z],scale));v=bf(__fadd_rn(v,__bfloat162float(a.db[col])));a.out[row*N+col]=__float2bfloat16_rn(__fadd_rn(v,__bfloat162float(a.residual[row*N+col])));}
 }
 asm volatile("bar.sync 1, 256;" ::: "memory");
}
