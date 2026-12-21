#define USE_PDL 1
#include <cuda/atomic>
// Cross Attention -> BF16 -> exact NVFP4 -> native O partial, SM120a.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_pipeline_primitives.h>
#include <stdint.h>
#include <math.h>
__device__ __forceinline__ float corrected_div(float x,float d,float inv){float q=__fmul_rn(x,inv);float rem=__fmaf_rn(-q,d,x);return copysignf(__fmaf_rn(rem,inv,q),x);}
__device__ __forceinline__ uint8_t fp4_pair(float x,float y){unsigned short result;asm("{.reg .b8 t;cvt.rn.satfinite.e2m1x2.f32 t,%2,%1;mov.b16 %0,{t,0};}":"=h"(result):"f"(x),"f"(y));return uint8_t(result);}
__device__ __forceinline__ uint32_t ld32(const uint8_t* p){return *(const uint32_t*)p;}
__device__ __forceinline__ float bf(float x){return __bfloat162float(__float2bfloat16_rn(x));}
__device__ __forceinline__ uint8_t enc4(float x){
 float a=fabsf(x);uint8_t c=0;
 if(a>0.25f)c=1;if(a>=0.75f)c=2;if(a>1.25f)c=3;if(a>=1.75f)c=4;
 if(a>2.5f)c=5;if(a>=3.5f)c=6;if(a>5.f)c=7;
 return c|((__float_as_uint(x)>>28)&8);
}
// BF16 x and positive finite E4M3 scale make every threshold*scale exact
// in FP32. This preserves the integer code without sixteen full divisions.
__device__ __forceinline__ uint8_t enc4_scaled_bf16(float x,float scale){
 float a=fabsf(x);float d=scale==0.f?1.f:scale;uint8_t c=0;
 if(a>0.25f*d)c=1;if(a>=0.75f*d)c=2;if(a>1.25f*d)c=3;if(a>=1.75f*d)c=4;
 if(a>2.5f*d)c=5;if(a>=3.5f*d)c=6;if(a>5.f*d)c=7;
 return c|((__float_as_uint(x)>>28)&8);
}
__global__ void scaled_encode_probe_kernel(const __nv_bfloat16* x,const float* scales,uint8_t* q,int count,int scount){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<count*scount)q[i]=enc4_scaled_bf16(__bfloat162float(x[i%count]),scales[i/count]);
}
extern "C" int attention_scaled_probe(void* x,void* scales,void* q,int count,int scount,uint64_t stream){
 scaled_encode_probe_kernel<<<(count*scount+255)/256,256,0,(cudaStream_t)stream>>>((__nv_bfloat16*)x,(float*)scales,(uint8_t*)q,count,scount);
 return (int)cudaGetLastError();
}
__device__ __forceinline__ void encode_attention_group(const __nv_bfloat16* input,uint8_t* output,uint8_t* sf_out){
 float vals[16],am=0;
 #pragma unroll
 for(int d=0;d<16;d++){vals[d]=__bfloat162float(input[d]);am=fmaxf(am,fabsf(vals[d]));}
 __nv_fp8_e4m3 sf(fminf(__fmul_rn(am,1.f/6.f),448.f));float scale=(float)sf;
 *sf_out=sf.__x;
 #pragma unroll
 for(int d=0;d<8;d++){float denom=scale==0.f?1.f:scale,inv=__fdividef(1.f,denom);output[d]=fp4_pair(corrected_div(vals[2*d],denom,inv),corrected_div(vals[2*d+1],denom,inv));}
}
__global__ void attention_quant_probe_kernel(const __nv_bfloat16* x,uint8_t* q,uint8_t* s,int groups){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<groups)encode_attention_group(x+i*16,q+i*8,s+i);
}
extern "C" int attention_quant_probe(void* x,void* q,void* s,int groups,uint64_t stream){
 attention_quant_probe_kernel<<<(groups+127)/128,128,0,(cudaStream_t)stream>>>((__nv_bfloat16*)x,(uint8_t*)q,(uint8_t*)s,groups);
 return (int)cudaGetLastError();
}

template<int LANES> __device__ __forceinline__ void encode_attention_parallel(const __nv_bfloat16* input,uint8_t* output,uint8_t* sf_out){
 constexpr int VALS=16/LANES;int lane=threadIdx.x%LANES;float vals[VALS],am=0;
 #pragma unroll
 for(int i=0;i<VALS;i++){vals[i]=__bfloat162float(input[lane*VALS+i]);am=fmaxf(am,fabsf(vals[i]));}
 #pragma unroll
 for(int d=LANES/2;d;d/=2)am=fmaxf(am,__shfl_xor_sync(0xffffffff,am,d,LANES));
 __nv_fp8_e4m3 sf(fminf(__fmul_rn(am,1.f/6.f),448.f));float denom=(float)sf;denom=denom==0.f?1.f:denom;
 if(lane==0)*sf_out=sf.__x;
 float inv=__fdividef(1.f,denom);
 #pragma unroll
 for(int i=0;i<VALS/2;i++)output[lane*(VALS/2)+i]=fp4_pair(corrected_div(vals[2*i],denom,inv),corrected_div(vals[2*i+1],denom,inv));
 __syncwarp();
}

__device__ __forceinline__ void mma4(float* d,uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,uint32_t b0,uint32_t b1,uint32_t sa,uint32_t sb){
 asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};"
 :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
 :"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"r"(sa),"r"(sb));
}
__device__ __forceinline__ void mma_bf16(float* d,uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,uint32_t b0,uint32_t b1){
 asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
 :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
 :"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
}
__device__ __forceinline__ uint32_t tf32(float x){
 uint32_t y;asm volatile("cvt.rna.tf32.f32 %0, %1;":"=r"(y):"f"(x));return y;
}
__device__ __forceinline__ int pidx(int row,int key,int bn){return row*bn+(key^((row&7)*4));}
__device__ __forceinline__ void mma_tf32(float* d,uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,uint32_t b0,uint32_t b1){
 asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
 :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
 :"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
}
template<int BN,int END=BN>
__device__ __forceinline__ void pv_fragment(const float* prob,const __nv_bfloat16* values,float acc[2][4],int lane,int warp){
 int g=lane/4,t=lane%4;
 #pragma unroll
 for(int kk=0;kk<END;kk+=8){
  float pa[4]={prob[pidx(g,kk+t,BN)],prob[pidx(g+8,kk+t,BN)],prob[pidx(g,kk+t+4,BN)],prob[pidx(g+8,kk+t+4,BN)]};
  uint32_t hi[4],lo[4];
  #pragma unroll
  for(int i=0;i<4;i++){hi[i]=tf32(pa[i]);lo[i]=tf32(__fsub_rn(pa[i],__uint_as_float(hi[i])));}
  #pragma unroll
  for(int j=0;j<1;j++){
   int col=warp*8+j*64+g;
   if(warp*8+j*64<48){
    uint32_t b0=__float_as_uint(__bfloat162float(values[(kk+t)*48+(col^(((kk+t)&1)*8))]));
    uint32_t b1=__float_as_uint(__bfloat162float(values[(kk+t+4)*48+(col^(((kk+t+4)&1)*8))]));
    mma_tf32(acc[j],lo[0],lo[1],lo[2],lo[3],b0,b1);
    mma_tf32(acc[j],hi[0],hi[1],hi[2],hi[3],b0,b1);
   }
  }
 }
}
template<int BN,int END=BN>
__device__ __forceinline__ void pv_16(const float* prob,const uint32_t* pairs,const __nv_bfloat16* values,float acc[2][4],int lane,int warp){
 int g=lane/4,t=lane%4;
 #pragma unroll
 for(int kk=0;kk<END;kk+=8){
  uint32_t hi[4],lo[4];
  #pragma unroll
  for(int i=0;i<4;i++){
   int id=pidx(g+(i%2)*8,kk+t+i/2*4,BN);
   hi[i]=__float_as_uint(prob[id]);lo[i]=pairs[id];
  }
  #pragma unroll
  for(int j=0;j<2;j++){
   int col=warp*16+j*8+g;
   {
    uint32_t b0=__float_as_uint(__bfloat162float(values[(kk+t)*48+(col^(((kk+t)&1)*8))]));
    uint32_t b1=__float_as_uint(__bfloat162float(values[(kk+t+4)*48+(col^(((kk+t+4)&1)*8))]));
    mma_tf32(acc[j],lo[0],lo[1],lo[2],lo[3],b0,b1);
    mma_tf32(acc[j],hi[0],hi[1],hi[2],hi[3],b0,b1);
   }
  }
 }
}
template<int BN,int END=BN>
__device__ __forceinline__ void pv_pairs(const float* prob,const uint32_t* pairs,const __nv_bfloat16* values,float acc[2][4],int lane,int warp){
 int g=lane/4,t=lane%4;
 #pragma unroll
 for(int kk=0;kk<END;kk+=8){
  uint32_t hi[4],lo[4];
  #pragma unroll
  for(int i=0;i<4;i++){
   int id=pidx(g+(i%2)*8,kk+t+i/2*4,BN);
   hi[i]=__float_as_uint(prob[id]);lo[i]=pairs[id];
  }
  #pragma unroll
  for(int j=0;j<1;j++){
   int col=warp*8+j*64+g;
   if(warp*8+j*64<48){
    uint32_t b0=__float_as_uint(__bfloat162float(values[(kk+t)*48+(col^(((kk+t)&1)*8))]));
    uint32_t b1=__float_as_uint(__bfloat162float(values[(kk+t+4)*48+(col^(((kk+t+4)&1)*8))]));
    mma_tf32(acc[j],lo[0],lo[1],lo[2],lo[3],b0,b1);
    mma_tf32(acc[j],hi[0],hi[1],hi[2],hi[3],b0,b1);
   }
  }
 }
}
template<int BN>
__global__ void pv_probe_kernel(const float* p,const __nv_bfloat16* v,float* out){
 __shared__ float prob[16*BN];__shared__ __nv_bfloat16 values[BN*48];
 for(int i=threadIdx.x;i<16*BN;i+=256)prob[pidx(i/BN,i%BN,BN)]=p[i];
 for(int i=threadIdx.x;i<BN*48;i+=256){
  int key=i/48,col=i%48;
  values[key*48+(col^((key&1)*8))]=v[key*48+col];
 }
 __syncthreads();
 int lane=threadIdx.x%32,warp=threadIdx.x/32,g=lane/4,t=lane%4;
 float acc[2][4]={};pv_fragment<BN>(prob,values,acc,lane,warp);
 #pragma unroll
 for(int j=0;j<1;j++){
  int col=warp*8+j*64+t*2;
  if(col<48){out[g*48+col]=acc[j][0];out[g*48+col+1]=acc[j][1];out[(g+8)*48+col]=acc[j][2];out[(g+8)*48+col+1]=acc[j][3];}
 }
}
extern "C" int attention_pv_probe(void* p,void* v,void* out,int N,uint64_t stream){
 if(N==32)pv_probe_kernel<32><<<1,256,0,(cudaStream_t)stream>>>((float*)p,(__nv_bfloat16*)v,(float*)out);
 else if(N==128)pv_probe_kernel<128><<<1,256,0,(cudaStream_t)stream>>>((float*)p,(__nv_bfloat16*)v,(float*)out);
 else return (int)cudaErrorInvalidValue;
 return (int)cudaGetLastError();
}

#include <cooperative_groups.h>
namespace cg=cooperative_groups;
constexpr int M=41,PM=48,K=1536;
struct AttentionArgs {
 const __nv_bfloat16 *residual,*scale,*shift;
 uint8_t *x,*xs;
 const uint8_t *qw,*qws; const float*qg; const __nv_bfloat16*qb;
 const __nv_bfloat16 *k,*v; const int*indices;
 const uint8_t *ow,*ows; const float*og; const __nv_bfloat16*ob;
 float* partial; __nv_bfloat16*out,*qkv; uint8_t*aq,*as;
 int* smids; int nk,nv;float eps;
};
__device__ int sfidx(int r,int g,int groups){return ((r/128)*(groups/4)+g/4)*512+(r%32)*16+((r%128)/32)*4+g%4;}
__device__ __forceinline__ float full_div(float x){float y;asm("div.full.f32 %0,%1,%2;":"=f"(y):"f"(x),"f"(1536.f));return y;}
__device__ __forceinline__ float triton_rsqrt(float x){float y;asm("rsqrt.approx.ftz.f32 %0,%1;":"=f"(y):"f"(x));return y;}
__device__ float sum128(float v,float* scratch){
 const int tid=threadIdx.x%128,lane=tid%32,warp=tid/32;
 #pragma unroll
 for(int d=16;d;d/=2)v=__fadd_rn(v,__shfl_xor_sync(0xffffffff,v,d));
 if(lane==0)scratch[warp]=v;asm volatile("bar.sync %0, 128;"::"r"(1+threadIdx.x/128):"memory");
 float4 sums=*(float4*)scratch;
 return __fadd_rn(__fadd_rn(sums.x,sums.z),__fadd_rn(sums.y,sums.w));
}
__device__ __forceinline__ int nxidx(int row,int byte){return (row/16*24+byte/32)*512+row%16*32+((byte%32)^((row&4)*4));}
__device__ __forceinline__ int nsidx(int row,int group){return (row/16*24+group/4)*64+row%16*4+group%4;}
__device__ float2 norm_moments(float s,float sq,float*scratch){
 int lane=threadIdx.x%32,warp=(threadIdx.x%128)/32;
 #pragma unroll
 for(int d=16;d;d/=2){s=__fadd_rn(s,__shfl_xor_sync(0xffffffff,s,d));sq=__fadd_rn(sq,__shfl_xor_sync(0xffffffff,sq,d));}
 if(!lane){scratch[warp*2]=s;scratch[warp*2+1]=sq;}asm volatile("bar.sync %0,128;"::"r"(1+threadIdx.x/128):"memory");
 s=lane<4?scratch[lane*2]:0;sq=lane<4?scratch[lane*2+1]:0;
 s=__fadd_rn(s,__shfl_xor_sync(0xffffffff,s,2));s=__fadd_rn(s,__shfl_xor_sync(0xffffffff,s,1));
 sq=__fadd_rn(sq,__shfl_xor_sync(0xffffffff,sq,2));sq=__fadd_rn(sq,__shfl_xor_sync(0xffffffff,sq,1));
 return make_float2(__shfl_sync(0xffffffff,s,0),__shfl_sync(0xffffffff,sq,0));
}
template<bool DEBUG=false>__device__ void norm_row(AttentionArgs a,int row,float*scratch){
 const int tid=threadIdx.x%128;auto*x=const_cast<uint8_t*>(a.x);auto*s=const_cast<uint8_t*>(a.xs);
 if(row>=M){
  if(row<PM)for(int i=tid;i<K/2;i+=128)x[nxidx(row,i)]=0;
  if(tid<K/16)s[nsidx(row,tid)]=0;
  return;
 }
 float values[16],centered[16],sum;
 #pragma unroll
 for(int half=0;half<2;half++){
  int c=tid*8+half*1024;uint4 raw=c<K?*reinterpret_cast<const uint4*>(a.residual+row*K+c):make_uint4(0,0,0,0);
  const __nv_bfloat16* vals=reinterpret_cast<const __nv_bfloat16*>(&raw);
  #pragma unroll
  for(int j=0;j<8;j++)values[half*8+j]=__bfloat162float(vals[j]);
 }
 uint4 scales[2],shifts[2];
 #pragma unroll
 for(int half=0;half<2;half++){int c=tid*8+half*1024;scales[half]=c<K?*reinterpret_cast<const uint4*>(a.scale+c):make_uint4(0,0,0,0);shifts[half]=c<K?*reinterpret_cast<const uint4*>(a.shift+c):make_uint4(0,0,0,0);}
 sum=values[0];
 #pragma unroll
 for(int j=1;j<16;j++)sum=__fadd_rn(sum,values[j]);
 float mean=full_div(sum128(sum,scratch));
 float vv[16];
 #pragma unroll
 for(int j=0;j<16;j++){int col=tid*8+j%8+(j/8)*1024;centered[j]=__fsub_rn(values[j],mean);vv[j]=col<K?__fmul_rn(centered[j],centered[j]):0;}
 sum=vv[0];
 #pragma unroll
 for(int j=1;j<16;j++)sum=__fadd_rn(sum,vv[j]);
 float inv=triton_rsqrt(__fadd_rn(full_div(sum128(sum,scratch+4)),a.eps));
 #pragma unroll
 for(int half=0;half<2;half++){
  float y[8],am=0;
  #pragma unroll
  for(int j=0;j<8;j++){int c=tid*8+half*1024+j; y[j]=__fmul_rn(centered[half*8+j],inv); if(c<K){y[j]=__fmul_rn(y[j],__fadd_rn(1.f,__bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&scales[half])[j])));y[j]=__fadd_rn(y[j],__bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&shifts[half])[j]));}am=fmaxf(am,fabsf(y[j]));}
  am=fmaxf(am,__shfl_xor_sync(0xffffffff,am,1));
  __nv_fp8_e4m3 sf(fminf(__fmul_rn(am,1.f/6.f),448.f));float denom=(float)sf;denom=denom==0?1.f:denom;
  int col=tid*8+half*1024;
  uint32_t packed=0;
  #pragma unroll
  for(int j=0;j<4;j++)packed|=uint32_t(fp4_pair(__fmul_rn(y[j*2],__fdividef(1.f,denom)),__fmul_rn(y[j*2+1],__fdividef(1.f,denom))))<<(8*j);
  if(col<K){
   *reinterpret_cast<uint32_t*>(x+nxidx(row,col/2))=packed;
   if(tid%2==0)s[nsidx(row,col/16)]=sf.__x;
   if constexpr(DEBUG)for(int j=0;j<8;j++)a.partial[row*K+col+j]=y[j];
  }
 }
}
__device__ float sum128_fast(float v,float* scratch){
 const int tid=threadIdx.x%128,lane=tid%32,warp=tid/32;
 #pragma unroll
 for(int d=16;d;d/=2)v=__fadd_rn(v,__shfl_xor_sync(0xffffffff,v,d));
 if(lane==0)scratch[warp]=v;asm volatile("bar.sync %0, 128;"::"r"(1+threadIdx.x/128):"memory");
 float4 sums=*(float4*)scratch;
 return __fadd_rn(__fadd_rn(sums.x,sums.z),__fadd_rn(sums.y,sums.w));
}
template<bool DEBUG=false>__device__ void norm_row_fast(AttentionArgs a,int row,float*scratch){
 const int tid=threadIdx.x%128;auto*x=const_cast<uint8_t*>(a.x);auto*s=const_cast<uint8_t*>(a.xs);
 if(row>=M){
  if(row<PM)for(int i=threadIdx.x;i<K/2;i+=128)x[nxidx(row,i)]=0;
  if(threadIdx.x<K/16)s[nsidx(row,tid)]=0;
  return;
 }
 float values[16],centered[16],sum;
 #pragma unroll
 for(int half=0;half<2;half++){
  int c=tid*8+half*1024;uint4 raw=c<K?*reinterpret_cast<const uint4*>(a.residual+row*K+c):make_uint4(0,0,0,0);
  const __nv_bfloat16* vals=reinterpret_cast<const __nv_bfloat16*>(&raw);
  #pragma unroll
  for(int j=0;j<8;j++)values[half*8+j]=__bfloat162float(vals[j]);
 }
 uint4 scales[2],shifts[2];
 #pragma unroll
 for(int half=0;half<2;half++){int c=tid*8+half*1024;scales[half]=c<K?*reinterpret_cast<const uint4*>(a.scale+c):make_uint4(0,0,0,0);shifts[half]=c<K?*reinterpret_cast<const uint4*>(a.shift+c):make_uint4(0,0,0,0);}
 sum=values[0];
 #pragma unroll
 for(int j=1;j<16;j++)sum=__fadd_rn(sum,values[j]);
 float mean=full_div(sum128_fast(sum,scratch));
 float vv[16];
 #pragma unroll
 for(int j=0;j<16;j++){int col=tid*8+j%8+(j/8)*1024;centered[j]=__fsub_rn(values[j],mean);vv[j]=col<K?__fmul_rn(centered[j],centered[j]):0;}
 sum=vv[0];
 #pragma unroll
 for(int j=1;j<16;j++)sum=__fadd_rn(sum,vv[j]);
 float inv=triton_rsqrt(__fadd_rn(full_div(sum128_fast(sum,scratch+4)),a.eps));
 #pragma unroll
 for(int half=0;half<2;half++){
  float y[8],am=0;
  #pragma unroll
  for(int j=0;j<8;j++){int c=tid*8+half*1024+j; y[j]=__fmul_rn(centered[half*8+j],inv); if(c<K){y[j]=__fmul_rn(y[j],__fadd_rn(1.f,__bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&scales[half])[j])));y[j]=__fadd_rn(y[j],__bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&shifts[half])[j]));}am=fmaxf(am,fabsf(y[j]));}
  am=fmaxf(am,__shfl_xor_sync(0xffffffff,am,1));
  __nv_fp8_e4m3 sf(fminf(__fmul_rn(am,1.f/6.f),448.f));float denom=(float)sf;denom=denom==0?1.f:denom;
  int col=tid*8+half*1024;
  uint32_t packed=0;
  #pragma unroll
  for(int j=0;j<4;j++)packed|=uint32_t(fp4_pair(corrected_div(y[j*2],denom,__fdividef(1.f,denom)),corrected_div(y[j*2+1],denom,__fdividef(1.f,denom))))<<(8*j);
  if(col<K && threadIdx.x<128){
   *reinterpret_cast<uint32_t*>(x+nxidx(row,col/2))=packed;
   if(tid%2==0)s[nsidx(row,col/16)]=sf.__x;
   if constexpr(DEBUG)for(int j=0;j<8;j++)a.partial[row*K+col+j]=y[j];
  }
 }
}

struct NormPrepared {uint4 scales[2],shifts[2];};
__device__ __forceinline__ void prefetch_norm(AttentionArgs a,NormPrepared&p){
 #pragma unroll
 for(int half=0;half<2;half++){int c=(threadIdx.x%128)*8+half*1024;p.scales[half]=c<K?*reinterpret_cast<const uint4*>(a.scale+c):make_uint4(0,0,0,0);p.shifts[half]=c<K?*reinterpret_cast<const uint4*>(a.shift+c):make_uint4(0,0,0,0);}
}
template<bool DEBUG=false>__device__ void norm_row_prefetched(AttentionArgs a,int row,float*scratch,const NormPrepared&prepared){
 const int tid=threadIdx.x%128;auto*x=const_cast<uint8_t*>(a.x);auto*s=const_cast<uint8_t*>(a.xs);
 if(row>=M){
  if(row<PM)for(int i=tid;i<K/2;i+=128)x[nxidx(row,i)]=0;
  if(tid<K/16)s[nsidx(row,tid)]=0;
  return;
 }
 float values[16],centered[16],sum;
 #pragma unroll
 for(int half=0;half<2;half++){
  int c=tid*8+half*1024;uint4 raw=c<K?*reinterpret_cast<const uint4*>(a.residual+row*K+c):make_uint4(0,0,0,0);
  const __nv_bfloat16* vals=reinterpret_cast<const __nv_bfloat16*>(&raw);
  #pragma unroll
  for(int j=0;j<8;j++)values[half*8+j]=__bfloat162float(vals[j]);
 }
 const uint4*scales=prepared.scales;const uint4*shifts=prepared.shifts;
 sum=values[0];
 #pragma unroll
 for(int j=1;j<16;j++)sum=__fadd_rn(sum,values[j]);
 float sq=__fmul_rn(values[0],values[0]);
 #pragma unroll
 for(int j=1;j<16;j++)sq=__fadd_rn(sq,__fmul_rn(values[j],values[j]));
 float2 moments=norm_moments(sum,sq,scratch);float mean=full_div(moments.x);
 float variance=__fsub_rn(full_div(moments.y),__fmul_rn(mean,mean));
 float inv=triton_rsqrt(__fadd_rn(fmaxf(variance,0.f),a.eps));
 #pragma unroll
 for(int j=0;j<16;j++)centered[j]=__fsub_rn(values[j],mean);
 #pragma unroll
 for(int half=0;half<2;half++){
  float y[8],am=0;
  #pragma unroll
  for(int j=0;j<8;j++){int c=tid*8+half*1024+j; y[j]=__fmul_rn(centered[half*8+j],inv); if(c<K){y[j]=__fmul_rn(y[j],__fadd_rn(1.f,__bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&scales[half])[j])));y[j]=__fadd_rn(y[j],__bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&shifts[half])[j]));}am=fmaxf(am,fabsf(y[j]));}
  am=fmaxf(am,__shfl_xor_sync(0xffffffff,am,1));
  __nv_fp8_e4m3 sf(fminf(__fmul_rn(am,1.f/6.f),448.f));float denom=(float)sf;denom=denom==0?1.f:denom;
  int col=tid*8+half*1024;
  uint32_t packed=0;
  #pragma unroll
  for(int j=0;j<4;j++)packed|=uint32_t(fp4_pair(corrected_div(y[j*2],denom,__fdividef(1.f,denom)),corrected_div(y[j*2+1],denom,__fdividef(1.f,denom))))<<(8*j);
  if(col<K){
   *reinterpret_cast<uint32_t*>(x+nxidx(row,col/2))=packed;
   if(tid%2==0)s[nsidx(row,col/16)]=sf.__x;
   if constexpr(DEBUG)for(int j=0;j<8;j++)a.partial[row*K+col+j]=y[j];
  }
 }
}
template<int BN,bool DEBUG>
__device__ void cross_task(const uint8_t* X,const uint8_t* XS,const uint8_t* QW,const uint8_t* QWS,
 const float* QG,const __nv_bfloat16* QB,const __nv_bfloat16* K,const __nv_bfloat16* V,
 const int* indices,const uint8_t* W,const uint8_t* WS,float* partial,
 __nv_bfloat16* debug_att,uint8_t* debug_q,uint8_t* debug_s,__nv_bfloat16* debug_projection,float* debug_raw,int M,int NK,int NV,float scaling,int task,uint8_t* storage){
 constexpr int D=48,H=32,C=1536,DN=1536;
 int head=task%32,mb=(task/32)*16,db=0;
 int lane=threadIdx.x%32,warp=threadIdx.x/32,g=lane/4,t=lane%4;
 struct __align__(16) OWeights {uint8_t q[DN*32];uint8_t s[DN*4];};
 struct __align__(16) QOperands {uint8_t a[24*16*32];uint8_t w[24*48*32];uint8_t as[24*16*4];uint8_t ws[24*48*4];};
 union Work {QOperands projection;OWeights weights;};

 Work& work=*(Work*)storage;
 __nv_bfloat16* values=(__nv_bfloat16*)(storage+sizeof(Work));
 float* prob=(float*)(values+BN*48);
 __nv_bfloat16* query=(__nv_bfloat16*)prob;
 uint8_t* aq=(uint8_t*)(prob+16*BN);
 uint8_t* ascale=aq+16*32;
 // Both Q and K stay BF16 for native QK MMA. Scaling follows the FP32 dot.
 // Preload the small index list once; reuse addresses for both K and V.
 // The independent loads precede cp.async issuance rather than serializing
 // each copy iteration behind a fresh global index fetch.
 constexpr int COPIES=BN/32;
 int offsets[COPIES];int col=(threadIdx.x%8)*8;
 #pragma unroll
 for(int it=0;it<COPIES;it++){
  int key=threadIdx.x/8+it*32;
  offsets[it]=key<NV?indices[key]*C+head*D+col:0;
 }
 #pragma unroll
 for(int it=0;it<COPIES;it++){
  int key=threadIdx.x/8+it*32;bool valid=key<NV && col<D;
  if(col<D)__pipeline_memcpy_async(values+key*48+(col^((key&1)*8)),valid?K+offsets[it]:K,16,valid?0:16);
 }
 __pipeline_commit();
 // Full Q operands fit exactly in the later O-weight region (55,296B).
 // A is shared by all Q-projection warps, rather than loaded repeatedly.
 for(int i=threadIdx.x;i<24*16*2;i+=256){
  int kb=i/(16*2),row=(i/2)%16,half=i%2;
  __pipeline_memcpy_async(work.projection.a+(kb*16+row)*32+(half*16^((row&4)*4)),X+(mb+row)*768+kb*32+half*16,16);
 }
 for(int i=threadIdx.x;i<24*48*2;i+=256){
  int kb=i/(48*2),row=(i/2)%48,half=i%2;
  __pipeline_memcpy_async(work.projection.w+(kb*48+row)*32+(half*16^((row&4)*4)),QW+(kb*C+head*48+row)*32+half*16,16);
 }
 for(int i=threadIdx.x;i<24*16;i+=256){
  int kb=i/16,row=i%16,sr=mb+row;
  int si=((sr/128)*24+kb)*512+(sr%32)*16+((sr%128)/32)*4;
  __pipeline_memcpy_async(work.projection.as+i*4,XS+si,4);
 }
 for(int i=threadIdx.x;i<24*48/4;i+=256){
  int kb=i/(48/4),row=(i%(48/4))*4;
  __pipeline_memcpy_async(work.projection.ws+(kb*48+row)*4,QWS+(kb*C+head*48+row)*4,16);
 }
 __pipeline_commit();
 __pipeline_wait_prior(0);
 __syncthreads(); // Q operands and K are now visible to all consumers.
 // Native Q projection consumes current encoded hidden state from shared storage.
 // K waits in disjoint storage until Q is ready; V is deferred until K is released.
 float qacc[2][4]={};
 for(int kb=0;kb<24;kb++){
  const uint8_t* ap=work.projection.a+(kb*16+g)*32;
  uint32_t a0=ld32(ap+(t*4^((g&4)*4))),a1=ld32(ap+8*32+(t*4^((g&4)*4)));
  uint32_t a2=ld32(ap+((t*4+16)^((g&4)*4))),a3=ld32(ap+8*32+((t*4+16)^((g&4)*4)));
  uint32_t sa=ld32(work.projection.as+(kb*16+g+(t%2)*8)*4);
  #pragma unroll
  for(int j=0;j<1;j++){
   int nr=warp*8+j*64+g;
   if(warp*8+j*64<48){
    const uint8_t* bp=work.projection.w+(kb*48+nr)*32;
    uint32_t sb=ld32(work.projection.ws+(kb*48+nr)*4);
    mma4(qacc[j],a0,a1,a2,a3,ld32(bp+(t*4^((nr&4)*4))),ld32(bp+((t*4+16)^((nr&4)*4))),sa,sb);
   }
  }
 }
 float qscale=*QG;
 #pragma unroll
 for(int j=0;j<1;j++){
  int col=warp*8+j*64+t*2;
  if(col<48){
   float b0=__bfloat162float(QB[head*48+col]),b1=__bfloat162float(QB[head*48+col+1]);
   float qa[4]={bf(bf(__fmul_rn(qacc[j][0],qscale))+b0),bf(bf(__fmul_rn(qacc[j][1],qscale))+b1),
                bf(bf(__fmul_rn(qacc[j][2],qscale))+b0),bf(bf(__fmul_rn(qacc[j][3],qscale))+b1)};
   query[g*64+(col^((g&7)*8))]=__float2bfloat16_rn(qa[0]);
   query[g*64+((col+1)^((g&7)*8))]=__float2bfloat16_rn(qa[1]);
   query[(g+8)*64+(col^((g&7)*8))]=__float2bfloat16_rn(qa[2]);
   query[(g+8)*64+((col+1)^((g&7)*8))]=__float2bfloat16_rn(qa[3]);
   if(DEBUG && true){
    if(mb+g<M){
     debug_projection[(mb+g)*C+head*48+col]=__float2bfloat16_rn(qa[0]);debug_projection[(mb+g)*C+head*48+col+1]=__float2bfloat16_rn(qa[1]);
     debug_raw[(mb+g)*C+head*48+col]=qacc[j][0];debug_raw[(mb+g)*C+head*48+col+1]=qacc[j][1];
    }
    if(mb+g+8<M){
     debug_projection[(mb+g+8)*C+head*48+col]=__float2bfloat16_rn(qa[2]);debug_projection[(mb+g+8)*C+head*48+col+1]=__float2bfloat16_rn(qa[3]);
     debug_raw[(mb+g+8)*C+head*48+col]=qacc[j][2];debug_raw[(mb+g+8)*C+head*48+col+1]=qacc[j][3];
    }
   }
  }
 }
 __pipeline_wait_prior(0);
 __syncthreads();
 float score_mma[(BN+63)/64][4]={};
 #pragma unroll
 for(int kk=0;kk<48;kk+=16){
  const __nv_bfloat16* ap=query+g*64;
  uint32_t a0=*(const uint32_t*)(ap+((kk+t*2)^((g&7)*8)));
  uint32_t a1=*(const uint32_t*)(ap+8*64+((kk+t*2)^((g&7)*8)));
  uint32_t a2=*(const uint32_t*)(ap+((kk+t*2+8)^((g&7)*8)));
  uint32_t a3=*(const uint32_t*)(ap+8*64+((kk+t*2+8)^((g&7)*8)));
  #pragma unroll
  for(int j=0;j<(BN+63)/64;j++){
   if(warp*8+j*64<BN){
   int key=warp*8+j*64+g;const __nv_bfloat16* bp=values+key*48;
   uint32_t b0=*(const uint32_t*)(bp+((kk+t*2)^((key&1)*8)));
   uint32_t b1=*(const uint32_t*)(bp+((kk+t*2+8)^((key&1)*8)));
   mma_bf16(score_mma[j],a0,a1,a2,a3,b0,b1);
   }
  }
 }
 __syncthreads(); // all QK consumers release Q storage
 #pragma unroll
 for(int j=0;j<(BN+63)/64;j++){
  int col=warp*8+j*64+t*2;
  if(col<BN){
  prob[pidx(g,col,BN)]=__fmul_rn(score_mma[j][0],0.14433756729740646f);
  prob[pidx(g,col+1,BN)]=__fmul_rn(score_mma[j][1],0.14433756729740646f);
  prob[pidx(g+8,col,BN)]=__fmul_rn(score_mma[j][2],0.14433756729740646f);
  prob[pidx(g+8,col+1,BN)]=__fmul_rn(score_mma[j][3],0.14433756729740646f);
  }
 }
 __syncthreads(); // every QK consumer has released key storage
 // All Q projection and QK consumers have completed. Reuse Q storage for O,
 // and K storage for V. Commit V first so PV can wait only for its own input.
 #pragma unroll
 for(int it=0;it<COPIES;it++){
  int key=threadIdx.x/8+it*32;bool valid=key<NV && col<D;
  if(col<D)__pipeline_memcpy_async(values+key*48+(col^((key&1)*8)),valid?V+offsets[it]:V,16,valid?0:16);
 }
 __pipeline_commit();
 // O remains in flight while softmax and PV consume V.

 for(int i=threadIdx.x;i<DN*2;i+=256)
  __pipeline_memcpy_async(work.weights.q+(i/2)*32+((i%2)*16^(((i/2)&4)*4)),W+(head*C+db)*32+i*16,16);
 for(int i=threadIdx.x;i<DN/4;i+=256)
  __pipeline_memcpy_async(work.weights.s+i*16,WS+(head*C+db)*4+i*16,16);
 __pipeline_commit();
 #pragma unroll
 for(int rr=0;rr<2;rr++){
  int row=warp+rr*8;float score[BN/32];
  #pragma unroll
  for(int z=0;z<BN/32;z++)score[z]=prob[pidx(row,lane+z*32,BN)];
  float mx=-INFINITY;
  #pragma unroll
  for(int z=0;z<BN/32;z++){if(lane+z*32>=NV)score[z]=-INFINITY;mx=fmaxf(mx,score[z]);}
  #pragma unroll
  for(int delta=16;delta>0;delta/=2)mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,delta));
  float sum=0;
  #pragma unroll
  for(int z=0;z<BN/32;z++){score[z]=__expf(score[z]-mx);sum+=score[z];}
  #pragma unroll
  for(int delta=16;delta>0;delta/=2)sum+=__shfl_xor_sync(0xffffffff,sum,delta);
  #pragma unroll
  for(int z=0;z<BN/32;z++)prob[pidx(row,lane+z*32,BN)]=corrected_div(score[z],sum,__fdividef(1.f,sum));
 }
 __pipeline_wait_prior(1); // wait V, allow the later O-weight group to overlap PV
 __syncthreads(); // all V producers are complete before PV
 float pv[2][4]={};pv_fragment<BN>(prob,values,pv,lane,warp);
 __syncthreads(); // all PV consumers release probability storage
 #pragma unroll
 for(int j=0;j<1;j++){
  int col=warp*8+j*64+t*2;
  if(col<D){
   query[g*D+col]=__float2bfloat16_rn(pv[j][0]);query[g*D+col+1]=__float2bfloat16_rn(pv[j][1]);
   query[(g+8)*D+col]=__float2bfloat16_rn(pv[j][2]);query[(g+8)*D+col+1]=__float2bfloat16_rn(pv[j][3]);
   if(DEBUG && true){
    if(mb+g<M){debug_att[(mb+g)*C+head*D+col]=__float2bfloat16_rn(pv[j][0]);debug_att[(mb+g)*C+head*D+col+1]=__float2bfloat16_rn(pv[j][1]);}
    if(mb+g+8<M){debug_att[(mb+g+8)*C+head*D+col]=__float2bfloat16_rn(pv[j][2]);debug_att[(mb+g+8)*C+head*D+col+1]=__float2bfloat16_rn(pv[j][3]);}
   }
  }
 }
 __syncthreads();
 if(threadIdx.x<16){ascale[threadIdx.x*4+3]=0;*(uint64_t*)(aq+threadIdx.x*32+24)=0;}
 for(int group=threadIdx.x;group<16*3;group+=256){
  int row=group/3,cg=group%3;
  encode_attention_group(query+row*D+cg*16,aq+row*32+cg*8,ascale+row*4+cg);
  if(DEBUG && true && mb+row<M){
   #pragma unroll
   for(int d=0;d<8;d++)debug_q[(mb+row)*(C/2)+head*24+cg*8+d]=aq[row*32+cg*8+d];
   debug_s[(mb+row)*(C/16)+head*3+cg]=ascale[row*4+cg];
  }
 }
 __pipeline_wait_prior(0);
 __syncthreads();
 const uint8_t* ap=aq+g*32+t*4;
 uint32_t a0=ld32(ap),a1=ld32(ap+8*32),a2=ld32(ap+16),a3=ld32(ap+8*32+16);
 uint32_t sa=ld32(ascale+(g+(t%2)*8)*4);
 float acc[DN/64][4]={};
 #pragma unroll
 for(int j=0;j<DN/64;j++){
  int nr=warp*8+j*64+g;
  const uint8_t* bp=work.weights.q+nr*32;
  uint32_t sb=ld32(work.weights.s+nr*4);
  mma4(acc[j],a0,a1,a2,a3,ld32(bp+(t*4^((nr&4)*4))),ld32(bp+((t*4+16)^((nr&4)*4))),sa,sb);
 }
 #pragma unroll
 for(int j=0;j<DN/64;j++){
  int col=db+warp*8+j*64+t*2;
  int base=(head*M+mb+g)*C+col;
  if(mb+g<M){partial[base]=acc[j][0];partial[base+1]=acc[j][1];}
  if(mb+g+8<M){partial[base+8*C]=acc[j][2];partial[base+8*C+1]=acc[j][3];}
 }
}

__device__ void finish_attention(AttentionArgs a){
 for(int i=blockIdx.x*256+threadIdx.x;i<M*K;i+=gridDim.x*256){
  float v=0;for(int head=0;head<32;head++)v=__fadd_rn(v,a.partial[head*M*K+i]);
  v=bf(__fmul_rn(v,*a.og));v=bf(__fadd_rn(v,__bfloat162float(a.ob[i%K])));
  a.out[i]=__float2bfloat16_rn(__fadd_rn(v,__bfloat162float(a.residual[i])));
 }
}
template<int BN,bool FULL> __global__ void cross_kernel(AttentionArgs a){
 extern __shared__ __align__(16) uint8_t storage[];
 __shared__ __align__(16) float scratch[8];auto grid=cg::this_grid();
 if(a.smids&&threadIdx.x==0){unsigned sm;asm("mov.u32 %0, %%smid;":"=r"(sm));a.smids[blockIdx.x]=sm;}
 if constexpr(FULL){if(blockIdx.x<128)norm_row(a,blockIdx.x,scratch);grid.sync();}
 for(int task=blockIdx.x;task<96;task+=gridDim.x){
  cross_task<BN,false>(a.x,a.xs,a.qw,a.qws,a.qg,a.qb,a.k,a.v,a.indices,a.ow,a.ows,a.partial,nullptr,nullptr,nullptr,nullptr,nullptr,M,a.nk,a.nv,0,task,storage);
  __syncthreads();
 }
 if constexpr(FULL){grid.sync();finish_attention(a);}
}
__global__ void attention_norm(AttentionArgs a){__shared__ __align__(16) float scratch[8];norm_row(a,blockIdx.x,scratch);}
__global__ void attention_finish(AttentionArgs a){finish_attention(a);}
template<int BN> int cross_launch(AttentionArgs a,bool full,cudaStream_t stream){
 constexpr int shared=BN==32?60992:76352;
 cudaError_t e;
 if(full){
  e=cudaFuncSetAttribute(cross_kernel<BN,true>,cudaFuncAttributeMaxDynamicSharedMemorySize,shared);if(e)return e;
  void* args[]={&a};return cudaLaunchCooperativeKernel((void*)cross_kernel<BN,true>,170,256,args,shared,stream);
 }
 e=cudaFuncSetAttribute(cross_kernel<BN,false>,cudaFuncAttributeMaxDynamicSharedMemorySize,shared);if(e)return e;
 attention_norm<<<128,256,0,stream>>>(a);
 cross_kernel<BN,false><<<96,256,shared,stream>>>(a);
 attention_finish<<<170,256,0,stream>>>(a);
 return cudaGetLastError();
}
extern "C" int run_cross_original(AttentionArgs a,int full,uint64_t stream){
 return a.nv<=32?cross_launch<32>(a,full,(cudaStream_t)stream):cross_launch<128>(a,full,(cudaStream_t)stream);
}
extern "C" int run_attention_norm(AttentionArgs a,uint64_t stream){attention_norm<<<128,256,0,(cudaStream_t)stream>>>(a);return cudaGetLastError();}
template<bool OUTPUT> __device__ void preload_projection(AttentionArgs,int,uint8_t*);
template<int BN,bool EARLY=false> __device__ void self_attention_task(AttentionArgs a,int task,uint8_t* storage){
 constexpr bool DEBUG=false;
 const __nv_bfloat16* Q=a.qkv;const __nv_bfloat16* K=a.qkv+48*1536;const __nv_bfloat16* V=a.qkv+2*48*1536;
 const int* indices=a.indices;int NV=41;
 constexpr int D=48,H=32,C=1536,DN=1536;
 int head=task%32,mb=(task/32)*16,db=0;
 int lane=threadIdx.x%32,warp=threadIdx.x/32,g=lane/4,t=lane%4;
 struct __align__(16) OWeights {uint8_t q[DN*32];uint8_t s[DN*4];};
 struct __align__(16) QOperands {uint8_t a[24*16*32];uint8_t w[24*48*32];uint8_t as[24*16*4];uint8_t ws[24*48*4];};
 union Work {QOperands projection;OWeights weights;};

 Work& work=*(Work*)storage;
 __nv_bfloat16* values=(__nv_bfloat16*)(storage+sizeof(Work));
 auto*vvalues=(__nv_bfloat16*)(storage+69632);float* prob=(float*)(values+BN*48);
 __nv_bfloat16* query=(__nv_bfloat16*)(storage+77824);
 uint8_t* aq=(uint8_t*)(prob+16*BN);
 uint8_t* ascale=aq+16*32;
 // Both Q and K stay BF16 for native QK MMA. Scaling follows the FP32 dot.
 // Preload the small index list once; reuse addresses for both K and V.
 // The independent loads precede cp.async issuance rather than serializing
 // each copy iteration behind a fresh global index fetch.
 constexpr int COPIES=BN/32;
 int offsets[COPIES];int col=(threadIdx.x%8)*8;
 #pragma unroll
 for(int it=0;it<COPIES;it++){
  int key=threadIdx.x/8+it*32;
  offsets[it]=key<NV?key*C+head*D+col:0;
 }
 #pragma unroll
 for(int it=0;it<COPIES;it++){
  int key=threadIdx.x/8+it*32;bool valid=key<NV && col<D;
  if(col<D && key<48)__pipeline_memcpy_async(values+key*48+(col^((key&1)*8)),valid?K+offsets[it]:K,16,valid?0:16);
 }
 __pipeline_commit();
 for(int i=threadIdx.x;i<16*8;i+=256){
  int row=i/8,col=(i%8)*8;bool valid=mb+row<M && col<D;
  __pipeline_memcpy_async(query+row*64+(col^((row&7)*8)),valid?Q+(mb+row)*C+head*48+col:Q,16,valid?0:16);
 }
 __pipeline_commit();
 #pragma unroll
 for(int it=0;it<COPIES;it++){
  int key=threadIdx.x/8+it*32;bool valid=key<NV && col<D;
  if(col<D && key<48)__pipeline_memcpy_async(vvalues+key*48+(col^((key&1)*8)),valid?V+offsets[it]:V,16,valid?0:16);
 }
 __pipeline_commit();
 __pipeline_wait_prior(1);__syncthreads();
 float score_mma[(BN+63)/64][4]={};
 #pragma unroll
 for(int kk=0;kk<48;kk+=16){
  unsigned ar=lane%16,ac=(kk+lane/16*8)^((ar&7)*8),addr=__cvta_generic_to_shared(query+ar*64+ac);
  uint32_t a0,a1,a2,a3;asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(a0),"=r"(a1),"=r"(a2),"=r"(a3):"r"(addr));
  #pragma unroll
  for(int j=0;j<(BN+63)/64;j++){
   if(warp*8+j*64<48){
   unsigned br=warp*8+j*64+lane%8,bc=(kk+lane/8%2*8)^((br&1)*8),ba=__cvta_generic_to_shared(values+br*48+bc);
   uint32_t b0,b1;asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];":"=r"(b0),"=r"(b1):"r"(ba));
   mma_bf16(score_mma[j],a0,a1,a2,a3,b0,b1);
   }
  }
 }
 
 #pragma unroll
 for(int j=0;j<(BN+63)/64;j++){
  int col=warp*8+j*64+t*2;
  if(col<48){
  prob[pidx(g,col,BN)]=__fmul_rn(score_mma[j][0],0.14433756729740646f);
  prob[pidx(g,col+1,BN)]=__fmul_rn(score_mma[j][1],0.14433756729740646f);
  prob[pidx(g+8,col,BN)]=__fmul_rn(score_mma[j][2],0.14433756729740646f);
  prob[pidx(g+8,col+1,BN)]=__fmul_rn(score_mma[j][3],0.14433756729740646f);
  }
 }
 __syncthreads(); // every QK consumer has released key storage
 // All Q projection and QK consumers have completed. Reuse Q storage for O,
 // and K storage for V. Commit V first so PV can wait only for its own input.

 // O remains in flight while softmax and PV consume V.

 auto*pairs=reinterpret_cast<uint32_t*>(storage);
 float score2[2][BN/32],peak[2]={-INFINITY,-INFINITY},sums[2]={};
 #pragma unroll
 for(int z=0;z<BN/32;z++)for(int u=0;u<2;u++){
  float sc=lane+z*32<NV?prob[pidx(warp+u*8,lane+z*32,BN)]:-INFINITY;
  score2[u][z]=sc;peak[u]=fmaxf(peak[u],sc);
 }
 #pragma unroll
 for(int d=16;d;d/=2)for(int u=0;u<2;u++)peak[u]=fmaxf(peak[u],__shfl_xor_sync(0xffffffff,peak[u],d));
 #pragma unroll
 for(int z=0;z<BN/32;z++)for(int u=0;u<2;u++){
   float sc=__expf(score2[u][z]-peak[u]);score2[u][z]=sc;sums[u]=__fadd_rn(sums[u],sc);
 }
 #pragma unroll
 for(int d=16;d;d/=2)for(int u=0;u<2;u++)sums[u]=__fadd_rn(sums[u],__shfl_xor_sync(0xffffffff,sums[u],d));
 #pragma unroll
 for(int u=0;u<2;u++){
  int row=warp+u*8;float sum=sums[u];
  #pragma unroll
  for(int z=0;z<BN/32;z++){
    float v=corrected_div(score2[u][z],sum,__fdividef(1.f,sum));
    uint32_t hi=tf32(v),lo=tf32(__fsub_rn(v,__uint_as_float(hi)));
    int id=pidx(row,lane+z*32,BN);
    prob[id]=__uint_as_float(hi);pairs[id]=lo;
   }
  }
 __pipeline_wait_prior(0); // wait V, allow the later O-weight group to overlap PV
 __syncthreads(); // all V producers are complete before PV
 if constexpr(EARLY){if(blockIdx.x>=26)preload_projection<true>(a,blockIdx.x-26,storage);}

 if(warp<3){
  float pv[2][4]={};
  pv_16<BN,48>(prob,pairs,vvalues,pv,lane,warp);
  int l=lane%4,cg=warp,c=head*48+cg*16;
  #pragma unroll
  for(int u=0;u<2;u++){
   int r=mb+g+u*8;
   float vals[4],am=0;
   #pragma unroll
   for(int j=0;j<4;j++){
    vals[j]=bf(pv[j/2][u*2+j%2]);
    am=fmaxf(am,fabsf(vals[j]));
   }
  am=fmaxf(am,__shfl_xor_sync(0xffffffff,am,2,4));
  am=fmaxf(am,__shfl_xor_sync(0xffffffff,am,1,4));
  __nv_fp8_e4m3 sf(fminf(__fmul_rn(am,1.f/6.f),448.f));float denom=(float)sf;denom=denom==0.f?1.f:denom;
  float inv=__fdividef(1.f,denom);
  uint16_t b0=fp4_pair(corrected_div(vals[0],denom,inv),corrected_div(vals[1],denom,inv));
  uint16_t b1=fp4_pair(corrected_div(vals[2],denom,inv),corrected_div(vals[3],denom,inv));
   if(!l)a.as[nsidx(r,c/16)]=r<M?sf.__x:0;

   if(r>=M)b0=b1=0;
auto dst=a.aq+(r/16*24+c/64)*512+((r%8)*4+(c%32)/8)*16+((r%16/8)+(c%64/32)*2)*4;dst[l]=b0;dst[l+16]=b1;
  }
 }

}

struct __align__(16) ProjectionPipe {uint8_t x[2][512],w[2][2048],xs[2][64],ws[2][256];};
__device__ void projection_load(ProjectionPipe&p,int slot,int kb,int row,int col,int N,const uint8_t*x,const uint8_t*xs,const uint8_t*w,const uint8_t*ws){
 int tid=threadIdx.x;
 if(tid<32){int r=tid/2,b=tid%2*16;__pipeline_memcpy_async(p.x[slot]+r*32+(b^((r&4)*4)),x+(row+r)*768+kb*32+b,16);}
 if(tid<128){int r=tid/2,b=tid%2*16;__pipeline_memcpy_async(p.w[slot]+r*32+(b^((r&4)*4)),w+(kb*N+col+r)*32+b,16);}
 if(tid<16)__pipeline_memcpy_async(p.xs[slot]+tid*4,xs+sfidx(row+tid,kb*4,96),4);
 if(tid<16)__pipeline_memcpy_async(p.ws[slot]+tid*16,ws+(kb*N+col)*4+tid*16,16);
 __pipeline_commit();
}

template<int P>struct __align__(16) BulkOperands{uint8_t x[24][512],w[24][P*32],xs[24][64],ws[24][P*4];};
template<bool OUTPUT> __device__ void projection_task(AttentionArgs a,int task,uint8_t* storage){
 constexpr int N=OUTPUT?1536:4608,P=OUTPUT?32:96,J=(P+63)/64;
 int row=task/(N/P)*16,col=task%(N/P)*P;
 const uint8_t*x=OUTPUT?a.aq:a.x,*xs=OUTPUT?a.as:a.xs,*w=OUTPUT?a.ow:a.qw,*ws=OUTPUT?a.ows:a.qws;
 auto&p=*(BulkOperands<P>*)storage;int lane=threadIdx.x%32,warp=threadIdx.x/32,g=lane/4,t=lane%4;
 for(int i=threadIdx.x;i<24*32;i+=256){int kb=i/32,r=(i%32)/2,b=i%2*16;__pipeline_memcpy_async(p.x[kb]+r*32+(b^((r&4)*4)),x+(row+r)*768+kb*32+b,16);}
 for(int i=threadIdx.x;i<24*P*2;i+=256){int kb=i/(P*2),r=(i%(P*2))/2,b=i%2*16;__pipeline_memcpy_async(p.w[kb]+r*32+(b^((r&4)*4)),w+(kb*N+col+r)*32+b,16);}
 for(int i=threadIdx.x;i<24*16;i+=256){int kb=i/16,r=i%16;__pipeline_memcpy_async(p.xs[kb]+r*4,xs+sfidx(row+r,kb*4,96),4);}
 for(int i=threadIdx.x;i<24*P/4;i+=256){int kb=i/(P/4),r=i%(P/4)*4;__pipeline_memcpy_async(p.ws[kb]+r*4,ws+(kb*N+col+r)*4,16);}
 __pipeline_commit();__pipeline_wait_prior(0);__syncthreads();
 float sum[J][4]={},acc[J][4]={};
 #pragma unroll 6
 for(int kb=0;kb<24;kb++){
  unsigned ar=lane%16,ac=(lane/16)*16^((ar&4)*4),addr=__cvta_generic_to_shared(p.x[kb]+ar*32+ac);
  uint32_t a0,a1,a2,a3;asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(a0),"=r"(a1),"=r"(a2),"=r"(a3):"r"(addr));
  #pragma unroll
  for(int j=0;j<J;j++)if(warp*8+j*64<P){
   int nr=warp*8+j*64+g;unsigned br=warp*8+j*64+lane%8,bc=((lane/8)%2)*16^((br&4)*4),ba=__cvta_generic_to_shared(p.w[kb]+br*32+bc);
   uint32_t b0,b1;asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];":"=r"(b0),"=r"(b1):"r"(ba));
   mma4(acc[j],a0,a1,a2,a3,b0,b1,ld32(p.xs[kb]+(g+(t%2)*8)*4),ld32(p.ws[kb]+nr*4));
   if(kb%6==5)for(int z=0;z<4;z++){sum[j][z]=__fadd_rn(sum[j][z],acc[j][z]);acc[j][z]=0;}
  }
 }
 float global=OUTPUT?*a.og:*a.qg;const auto*bias=OUTPUT?a.ob:a.qb;
 #pragma unroll
 for(int j=0;j<J;j++)if(warp*8+j*64<P){
  #pragma unroll
  for(int z=0;z<4;z++){
   int r=row+g+(z/2)*8,c=col+warp*8+j*64+t*2+z%2;
   float v=bf(__fmul_rn(sum[j][z],global));v=bf(__fadd_rn(v,__bfloat162float(bias[c])));
   if constexpr(OUTPUT){if(r<M)a.out[r*1536+c]=__float2bfloat16_rn(__fadd_rn(v,__bfloat162float(a.residual[r*1536+c])));}
   else a.qkv[(c/1536)*48*1536+r*1536+c%1536]=__float2bfloat16_rn(r<M?v:0.f);
  }
 }
}
template<int PHASE>__global__ void self_phase(AttentionArgs a){
 extern __shared__ __align__(16) uint8_t storage[];
 if constexpr(PHASE==0)projection_task<false>(a,blockIdx.x,storage);
 if constexpr(PHASE==1)self_attention_task<64>(a,blockIdx.x,storage);
 if constexpr(PHASE==2)projection_task<true>(a,blockIdx.x,storage);
}
__global__ void self_complete(AttentionArgs a){
 extern __shared__ __align__(16) uint8_t storage[];__shared__ __align__(16) float scratch[8];auto grid=cg::this_grid();
 if(a.smids&&threadIdx.x==0){unsigned sm;asm("mov.u32 %0, %%smid;":"=r"(sm));a.smids[blockIdx.x]=sm;}
 if(blockIdx.x<128)norm_row(a,blockIdx.x,scratch);grid.sync();
 for(int task=blockIdx.x;task<144;task+=170){projection_task<false>(a,task,storage);__syncthreads();}grid.sync();
 if(blockIdx.x<96)self_attention_task<64>(a,blockIdx.x,storage);grid.sync();
 for(int task=blockIdx.x;task<72;task+=170)projection_task<true>(a,task,storage);
}
extern "C" int run_self_previous(AttentionArgs a,int full,uint64_t stream){
 auto st=(cudaStream_t)stream;constexpr int shared=97000;
 if(full){auto e=cudaFuncSetAttribute(self_complete,cudaFuncAttributeMaxDynamicSharedMemorySize,shared);if(e)return e;void*args[]={&a};return cudaLaunchCooperativeKernel((void*)self_complete,170,256,args,shared,st);}
 auto e=cudaFuncSetAttribute(self_phase<1>,cudaFuncAttributeMaxDynamicSharedMemorySize,shared);if(e)return e;
 cudaFuncSetAttribute(self_phase<0>,cudaFuncAttributeMaxDynamicSharedMemorySize,shared);cudaFuncSetAttribute(self_phase<2>,cudaFuncAttributeMaxDynamicSharedMemorySize,shared);attention_norm<<<128,256,0,st>>>(a);self_phase<0><<<144,256,shared,st>>>(a);self_phase<1><<<96,256,shared,st>>>(a);self_phase<2><<<72,256,shared,st>>>(a);return cudaGetLastError();
}
template<int BN,bool DEBUG>
__device__ void cross_qa_task(const uint8_t* X,const uint8_t* XS,const uint8_t* QW,const uint8_t* QWS,
 const float* QG,const __nv_bfloat16* QB,const __nv_bfloat16* K,const __nv_bfloat16* V,
 const int* indices,const uint8_t* W,const uint8_t* WS,float* partial,
 __nv_bfloat16* debug_att,uint8_t* debug_q,uint8_t* debug_s,__nv_bfloat16* debug_projection,float* debug_raw,int M,int NK,int NV,float scaling,int task,uint8_t* storage,uint8_t* global_q,uint8_t* global_s){
 constexpr int D=48,H=32,C=1536,DN=1536;
 int head=task%32,mb=(task/32)*16,db=0;
 int lane=threadIdx.x%32,warp=threadIdx.x/32,g=lane/4,t=lane%4;
 struct __align__(16) OWeights {uint8_t q[DN*32];uint8_t s[DN*4];};
 struct __align__(16) QOperands {uint8_t a[24*16*32];uint8_t w[24*48*32];uint8_t as[24*16*4];uint8_t ws[24*48*4];};
 union Work {QOperands projection;OWeights weights;};

 Work& work=*(Work*)storage;
 __nv_bfloat16* values=(__nv_bfloat16*)(storage+sizeof(Work));
 float* prob=(float*)(values+BN*48);
 __nv_bfloat16* query=(__nv_bfloat16*)prob;
 uint8_t* aq=(uint8_t*)(prob+16*BN);
 uint8_t* ascale=aq+16*32;
 // Both Q and K stay BF16 for native QK MMA. Scaling follows the FP32 dot.
 // Preload the small index list once; reuse addresses for both K and V.
 // The independent loads precede cp.async issuance rather than serializing
 // each copy iteration behind a fresh global index fetch.
 constexpr int COPIES=BN/32;
 int offsets[COPIES];int col=(threadIdx.x%8)*8;
 #pragma unroll
 for(int it=0;it<COPIES;it++){
  int key=threadIdx.x/8+it*32;
  offsets[it]=key<NV?indices[key]*C+head*D+col:0;
 }
 #pragma unroll
 for(int it=0;it<COPIES;it++){
  int key=threadIdx.x/8+it*32;bool valid=key<NV && col<D;
  if(col<D)__pipeline_memcpy_async(values+key*48+(col^((key&1)*8)),valid?K+offsets[it]:K,16,valid?0:16);
 }
 __pipeline_commit();
 // Full Q operands fit exactly in the later O-weight region (55,296B).
 // A is shared by all Q-projection warps, rather than loaded repeatedly.
 for(int i=threadIdx.x;i<24*16*2;i+=256){
  int kb=i/(16*2),row=(i/2)%16,half=i%2;
  __pipeline_memcpy_async(work.projection.a+(kb*16+row)*32+(half*16^((row&4)*4)),X+(mb+row)*768+kb*32+half*16,16);
 }
 for(int i=threadIdx.x;i<24*48*2;i+=256){
  int kb=i/(48*2),row=(i/2)%48,half=i%2;
  __pipeline_memcpy_async(work.projection.w+(kb*48+row)*32+(half*16^((row&4)*4)),QW+(kb*C+head*48+row)*32+half*16,16);
 }
 for(int i=threadIdx.x;i<24*16;i+=256){
  int kb=i/16,row=i%16,sr=mb+row;
  int si=((sr/128)*24+kb)*512+(sr%32)*16+((sr%128)/32)*4;
  __pipeline_memcpy_async(work.projection.as+i*4,XS+si,4);
 }
 for(int i=threadIdx.x;i<24*48/4;i+=256){
  int kb=i/(48/4),row=(i%(48/4))*4;
  __pipeline_memcpy_async(work.projection.ws+(kb*48+row)*4,QWS+(kb*C+head*48+row)*4,16);
 }
 __pipeline_commit();
 __pipeline_wait_prior(0);
 __syncthreads(); // Q operands and K are now visible to all consumers.
 // Native Q projection consumes current encoded hidden state from shared storage.
 // K waits in disjoint storage until Q is ready; V is deferred until K is released.
 float qacc[2][4]={};
 for(int kb=0;kb<24;kb++){
  const uint8_t* ap=work.projection.a+(kb*16+g)*32;
  uint32_t a0=ld32(ap+(t*4^((g&4)*4))),a1=ld32(ap+8*32+(t*4^((g&4)*4)));
  uint32_t a2=ld32(ap+((t*4+16)^((g&4)*4))),a3=ld32(ap+8*32+((t*4+16)^((g&4)*4)));
  uint32_t sa=ld32(work.projection.as+(kb*16+g+(t%2)*8)*4);
  #pragma unroll
  for(int j=0;j<1;j++){
   int nr=warp*8+j*64+g;
   if(warp*8+j*64<48){
    const uint8_t* bp=work.projection.w+(kb*48+nr)*32;
    uint32_t sb=ld32(work.projection.ws+(kb*48+nr)*4);
    mma4(qacc[j],a0,a1,a2,a3,ld32(bp+(t*4^((nr&4)*4))),ld32(bp+((t*4+16)^((nr&4)*4))),sa,sb);
   }
  }
 }
 float qscale=*QG;
 #pragma unroll
 for(int j=0;j<1;j++){
  int col=warp*8+j*64+t*2;
  if(col<48){
   float b0=__bfloat162float(QB[head*48+col]),b1=__bfloat162float(QB[head*48+col+1]);
   float qa[4]={bf(bf(__fmul_rn(qacc[j][0],qscale))+b0),bf(bf(__fmul_rn(qacc[j][1],qscale))+b1),
                bf(bf(__fmul_rn(qacc[j][2],qscale))+b0),bf(bf(__fmul_rn(qacc[j][3],qscale))+b1)};
   query[g*64+(col^((g&7)*8))]=__float2bfloat16_rn(qa[0]);
   query[g*64+((col+1)^((g&7)*8))]=__float2bfloat16_rn(qa[1]);
   query[(g+8)*64+(col^((g&7)*8))]=__float2bfloat16_rn(qa[2]);
   query[(g+8)*64+((col+1)^((g&7)*8))]=__float2bfloat16_rn(qa[3]);
   if(DEBUG && true){
    if(mb+g<M){
     debug_projection[(mb+g)*C+head*48+col]=__float2bfloat16_rn(qa[0]);debug_projection[(mb+g)*C+head*48+col+1]=__float2bfloat16_rn(qa[1]);
     debug_raw[(mb+g)*C+head*48+col]=qacc[j][0];debug_raw[(mb+g)*C+head*48+col+1]=qacc[j][1];
    }
    if(mb+g+8<M){
     debug_projection[(mb+g+8)*C+head*48+col]=__float2bfloat16_rn(qa[2]);debug_projection[(mb+g+8)*C+head*48+col+1]=__float2bfloat16_rn(qa[3]);
     debug_raw[(mb+g+8)*C+head*48+col]=qacc[j][2];debug_raw[(mb+g+8)*C+head*48+col+1]=qacc[j][3];
    }
   }
  }
 }
 __pipeline_wait_prior(0);
 __syncthreads();
 float score_mma[(BN+63)/64][4]={};
 #pragma unroll
 for(int kk=0;kk<48;kk+=16){
  const __nv_bfloat16* ap=query+g*64;
  uint32_t a0=*(const uint32_t*)(ap+((kk+t*2)^((g&7)*8)));
  uint32_t a1=*(const uint32_t*)(ap+8*64+((kk+t*2)^((g&7)*8)));
  uint32_t a2=*(const uint32_t*)(ap+((kk+t*2+8)^((g&7)*8)));
  uint32_t a3=*(const uint32_t*)(ap+8*64+((kk+t*2+8)^((g&7)*8)));
  #pragma unroll
  for(int j=0;j<(BN+63)/64;j++){
   if(warp*8+j*64<BN){
   int key=warp*8+j*64+g;const __nv_bfloat16* bp=values+key*48;
   uint32_t b0=*(const uint32_t*)(bp+((kk+t*2)^((key&1)*8)));
   uint32_t b1=*(const uint32_t*)(bp+((kk+t*2+8)^((key&1)*8)));
   mma_bf16(score_mma[j],a0,a1,a2,a3,b0,b1);
   }
  }
 }
 __syncthreads(); // all QK consumers release Q storage
 #pragma unroll
 for(int j=0;j<(BN+63)/64;j++){
  int col=warp*8+j*64+t*2;
  if(col<BN){
  prob[pidx(g,col,BN)]=__fmul_rn(score_mma[j][0],0.14433756729740646f);
  prob[pidx(g,col+1,BN)]=__fmul_rn(score_mma[j][1],0.14433756729740646f);
  prob[pidx(g+8,col,BN)]=__fmul_rn(score_mma[j][2],0.14433756729740646f);
  prob[pidx(g+8,col+1,BN)]=__fmul_rn(score_mma[j][3],0.14433756729740646f);
  }
 }
 __syncthreads(); // every QK consumer has released key storage
 // All Q projection and QK consumers have completed. Reuse Q storage for O,
 // and K storage for V. Commit V first so PV can wait only for its own input.
 #pragma unroll
 for(int it=0;it<COPIES;it++){
  int key=threadIdx.x/8+it*32;bool valid=key<NV && col<D;
  if(col<D)__pipeline_memcpy_async(values+key*48+(col^((key&1)*8)),valid?V+offsets[it]:V,16,valid?0:16);
 }
 __pipeline_commit();
 // O remains in flight while softmax and PV consume V.

 __pipeline_commit();
 #pragma unroll
 for(int rr=0;rr<2;rr++){
  int row=warp+rr*8;float score[BN/32];
  #pragma unroll
  for(int z=0;z<BN/32;z++)score[z]=prob[pidx(row,lane+z*32,BN)];
  float mx=-INFINITY;
  #pragma unroll
  for(int z=0;z<BN/32;z++){if(lane+z*32>=NV)score[z]=-INFINITY;mx=fmaxf(mx,score[z]);}
  #pragma unroll
  for(int delta=16;delta>0;delta/=2)mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,delta));
  float sum=0;
  #pragma unroll
  for(int z=0;z<BN/32;z++){score[z]=__expf(score[z]-mx);sum+=score[z];}
  #pragma unroll
  for(int delta=16;delta>0;delta/=2)sum+=__shfl_xor_sync(0xffffffff,sum,delta);
  #pragma unroll
  for(int z=0;z<BN/32;z++)prob[pidx(row,lane+z*32,BN)]=corrected_div(score[z],sum,__fdividef(1.f,sum));
 }
 __pipeline_wait_prior(0); // wait V, allow the later O-weight group to overlap PV
 __syncthreads(); // all V producers are complete before PV
 float pv[2][4]={};pv_fragment<BN>(prob,values,pv,lane,warp);
 __syncthreads(); // all PV consumers release probability storage
 #pragma unroll
 for(int j=0;j<1;j++){
  int col=warp*8+j*64+t*2;
  if(col<D){
   query[g*D+col]=__float2bfloat16_rn(pv[j][0]);query[g*D+col+1]=__float2bfloat16_rn(pv[j][1]);
   query[(g+8)*D+col]=__float2bfloat16_rn(pv[j][2]);query[(g+8)*D+col+1]=__float2bfloat16_rn(pv[j][3]);
   if(DEBUG && true){
    if(mb+g<M){debug_att[(mb+g)*C+head*D+col]=__float2bfloat16_rn(pv[j][0]);debug_att[(mb+g)*C+head*D+col+1]=__float2bfloat16_rn(pv[j][1]);}
    if(mb+g+8<M){debug_att[(mb+g+8)*C+head*D+col]=__float2bfloat16_rn(pv[j][2]);debug_att[(mb+g+8)*C+head*D+col+1]=__float2bfloat16_rn(pv[j][3]);}
   }
  }
 }
 __syncthreads();
 if(threadIdx.x<16){ascale[threadIdx.x*4+3]=0;*(uint64_t*)(aq+threadIdx.x*32+24)=0;}
 for(int group=threadIdx.x;group<16*3;group+=256){
  int row=group/3,cg=group%3;
  encode_attention_group(query+row*D+cg*16,aq+row*32+cg*8,ascale+row*4+cg);
  if(DEBUG && true && mb+row<M){
   #pragma unroll
   for(int d=0;d<8;d++)debug_q[(mb+row)*(C/2)+head*24+cg*8+d]=aq[row*32+cg*8+d];
   debug_s[(mb+row)*(C/16)+head*3+cg]=ascale[row*4+cg];
  }
 }
 __pipeline_wait_prior(0);
 __syncthreads();
 for(int i=threadIdx.x;i<16*32;i+=256)global_q[(head*48+mb)*32+i]=aq[i];
 for(int i=threadIdx.x;i<16*4;i+=256)global_s[(head*48+mb)*4+i]=ascale[i];
}

struct __align__(16) HeadPipe{uint8_t x[4][512],w[4][1024],xs[4][64],ws[4][128];};
struct HeadStorage{HeadPipe pipe[8];float partial[8][16*32];};
__device__ void head_load(HeadPipe&p,int slot,int head,AttentionArgs a,int row,int col){
 int lane=threadIdx.x%32;
 for(int i=lane;i<64;i+=32)__pipeline_memcpy_async(p.w[slot]+(i/2)*32+((i%2)*16^(((i/2)&4)*4)),a.ow+(head*1536+col)*32+i*16,16);
 if(lane<8)__pipeline_memcpy_async(p.ws[slot]+lane*16,a.ows+(head*1536+col)*4+lane*16,16);
 __pipeline_memcpy_async(p.x[slot]+lane*16,a.aq+(head*48+row)*32+lane*16,16);
 if(lane<4)__pipeline_memcpy_async(p.xs[slot]+lane*16,a.as+(head*48+row)*4+lane*16,16);
 __pipeline_commit();
}
__device__ void head_output(AttentionArgs a,int task,uint8_t* storage){
 auto&s=*(HeadStorage*)storage;int row=task/48*16,col=task%48*32;
 int lane=threadIdx.x%32,warp=threadIdx.x/32,g=lane/4,t=lane%4;auto&p=s.pipe[warp];float total[2]={};
 for(int round=0;round<4;round++)head_load(p,round,round*8+warp,a,row,col);
 for(int round=0;round<4;round++){
  if(round<3)__pipeline_wait_prior(3-round);else __pipeline_wait_prior(0);__syncwarp();
  unsigned ar=lane%16,ac=(lane/16)*16;unsigned addr=__cvta_generic_to_shared(p.x[round]+ar*32+ac);
  uint32_t a0,a1,a2,a3;asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(a0),"=r"(a1),"=r"(a2),"=r"(a3):"r"(addr));
  uint32_t sa=ld32(p.xs[round]+(g+(t%2)*8)*4);
  for(int j=0;j<4;j++){
   float acc[4]={};int nr=j*8+g;unsigned br=j*8+lane%8,bc=((lane/8)%2)*16^((br&4)*4),ba=__cvta_generic_to_shared(p.w[round]+br*32+bc);
   uint32_t b0,b1;asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];":"=r"(b0),"=r"(b1):"r"(ba));
   mma4(acc,a0,a1,a2,a3,b0,b1,sa,ld32(p.ws[round]+nr*4));
   int c=j*8+t*2;s.partial[warp][g*32+c]=acc[0];s.partial[warp][g*32+c+1]=acc[1];s.partial[warp][(g+8)*32+c]=acc[2];s.partial[warp][(g+8)*32+c+1]=acc[3];
  }
  __syncthreads();
  for(int w=0;w<8;w++)for(int z=0;z<2;z++)total[z]=__fadd_rn(total[z],s.partial[w][threadIdx.x*2+z]);
  __syncthreads();
 }
 for(int z=0;z<2;z++){
  int flat=threadIdx.x*2+z,r=row+flat/32,c=col+flat%32;
  if(r<M){float v=bf(__fmul_rn(total[z],*a.og));v=bf(__fadd_rn(v,__bfloat162float(a.ob[c])));a.out[r*K+c]=__float2bfloat16_rn(__fadd_rn(v,__bfloat162float(a.residual[r*K+c])));}
 }
}
template<int BN,bool FULL>__global__ void cross_complete(AttentionArgs a){
 extern __shared__ __align__(16) uint8_t storage[];__shared__ __align__(16) float scratch[8];auto grid=cg::this_grid();
 if(a.smids&&threadIdx.x==0){unsigned sm;asm("mov.u32 %0, %%smid;":"=r"(sm));a.smids[blockIdx.x]=sm;}
 if constexpr(FULL){if(blockIdx.x<128)norm_row(a,blockIdx.x,scratch);grid.sync();}
 if(blockIdx.x<96)cross_qa_task<BN,false>(a.x,a.xs,a.qw,a.qws,a.qg,a.qb,a.k,a.v,a.indices,a.ow,a.ows,a.partial,nullptr,nullptr,nullptr,nullptr,nullptr,M,a.nk,a.nv,0,blockIdx.x,storage,a.aq,a.as);
 if constexpr(FULL){grid.sync();if(blockIdx.x<144)head_output(a,blockIdx.x,storage);}
}
__global__ void cross_output(AttentionArgs a){extern __shared__ __align__(16) uint8_t storage[];head_output(a,blockIdx.x,storage);}
template<int BN>int complete_launch(AttentionArgs a,bool full,cudaStream_t st){
 constexpr int shared=76352+BN*48*2+2064;
 if(full){auto e=cudaFuncSetAttribute(cross_complete<BN,true>,cudaFuncAttributeMaxDynamicSharedMemorySize,shared);if(e)return e;void*args[]={&a};return cudaLaunchCooperativeKernel((void*)cross_complete<BN,true>,170,256,args,shared,st);}
 cudaFuncSetAttribute(cross_complete<BN,false>,cudaFuncAttributeMaxDynamicSharedMemorySize,shared);cudaFuncSetAttribute(cross_output,cudaFuncAttributeMaxDynamicSharedMemorySize,sizeof(HeadStorage));
 attention_norm<<<128,256,0,st>>>(a);cross_complete<BN,false><<<96,256,shared,st>>>(a);cross_output<<<144,256,sizeof(HeadStorage),st>>>(a);return cudaGetLastError();
}
extern "C" int run_cross_previous(AttentionArgs a,int full,uint64_t stream){return a.nv<=32?complete_launch<32>(a,full,(cudaStream_t)stream):complete_launch<128>(a,full,(cudaStream_t)stream);}
__device__ __forceinline__ void bulk_start(uint8_t*bar,int size){
 unsigned b=__cvta_generic_to_shared(bar);
 asm volatile("mbarrier.init.shared.b64 [%0],1;"::"r"(b):"memory");
 asm volatile("fence.proxy.async.shared::cta;":::"memory");
 asm volatile("mbarrier.arrive.expect_tx.shared.b64 _,[%0],%1;"::"r"(b),"r"(size):"memory");
}
__device__ __forceinline__ void bulk_go(uint8_t*dst,const uint8_t*src,int size,uint8_t*bar){
 asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];"::"r"(unsigned(__cvta_generic_to_shared(dst))),"l"(src),"r"(size),"r"(unsigned(__cvta_generic_to_shared(bar))):"memory");
}
__device__ __forceinline__ void bulk_done(uint8_t*bar){
 unsigned b=__cvta_generic_to_shared(bar);unsigned ok;
 do{asm volatile("{.reg .pred p; mbarrier.try_wait.parity.shared.b64 p,[%1],0; selp.u32 %0,1,0,p;}":"=r"(ok):"r"(b):"memory");}while(!ok);
 asm volatile("mbarrier.inval.shared.b64 [%0];"::"r"(b):"memory");
}
template<int D,int C>
__device__ __forceinline__ void prep_proj(uint8_t*wd,uint8_t*sd,const uint8_t*w,const uint8_t*ws,int col,uint8_t*bar){
 constexpr int size=24*D*32;
 bulk_start(bar,24*D*36);
 #pragma unroll
 for(int i=0;i<C;i++)bulk_go(wd+size/C*i,w+col*24*32+size/C*i,size/C,bar);
 bulk_go(sd,ws+col*24*4,24*D*4,bar);
}

template<bool OUTPUT> __device__ void preload_projection(AttentionArgs a,int task,uint8_t*storage){
 constexpr int N=OUTPUT?1536:4608,P=OUTPUT?32:96;
 int first=true?threadIdx.x:threadIdx.x-128;int stride=true?256:128;
 int col=task%(N/P)*P;const uint8_t*w=OUTPUT?a.ow:a.qw,*ws=OUTPUT?a.ows:a.qws;
 auto&p=*(BulkOperands<P>*)storage;
 if constexpr(OUTPUT?1:0){
  auto*w0=w+col*24*32;
  auto*s0=ws+col*24*4;
  #pragma unroll
  for(int i=first;i<24*P*2;i+=stride){
   uint8_t* dst=&p.w[0][0]+16*i;
   asm volatile("cp.async.cg.shared.global [%0],[%1],16;"::"r"((unsigned)__cvta_generic_to_shared(dst)),"l"(w0+16*i):"memory");
  }
  #pragma unroll
  for(int i=first;i<24*P/4;i+=stride){
   uint8_t* dst=&p.ws[0][0]+16*i;
   __pipeline_memcpy_async(dst,s0+16*i,16);
  }
  __pipeline_commit();return;
 }
 for(int i=first;i<24*P*2;i+=stride){int kb=i/(P*2),r=(i%(P*2))/2,b=i%2*16;__pipeline_memcpy_async(p.w[kb]+r*32+(b^((r&4)*4)),w+(kb*N+col+r)*32+b,16);}
 for(int i=first;i<24*P/4;i+=stride){int kb=i/(P/4),r=i%(P/4)*4;__pipeline_memcpy_async(p.ws[kb]+r*4,ws+(kb*N+col+r)*4,16);}
 __pipeline_commit();
}

struct SelfVecQ {uint4 w[6][3];uint2 sf[6][3];};
template<int L,int H> __device__ __forceinline__ void fetchSelfVecQ(AttentionArgs a,int task,SelfVecQ&rd){
 const int lane=threadIdx.x%32,g=threadIdx.x/64,warp=threadIdx.x/32%2;
 #pragma unroll
 for(int ai=L;ai<H;ai++){int i=H+L-1-ai;
  #pragma unroll
  for(int h=0;h<3;h++){
   int b=((task%48*24+g*6+i)*3+h)*2+warp;
   uint4& v=rd.w[i][h];uint2&q=rd.sf[i][h];
   asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(a.qw+b*512+lane*16):"memory");
   asm volatile("ld.global.v2.u32 {%0,%1}, [%2];":"=r"(q.x),"=r"(q.y):"l"(a.qws+b*64+lane/4*8):"memory");
  }
 }
}
__device__ void projection_parallel_qkv(float epi_scale,__nv_bfloat162* epi_bias,SelfVecQ&rd,AttentionArgs a,int task,uint8_t* storage){
 constexpr int P=96,N=4608;int row=task/48*16,col=task%48*96;
 auto&p=*(BulkOperands<P>*)storage;


 int lane=threadIdx.x%32,group=threadIdx.x/64,warp=(threadIdx.x/32)%2,g=lane/4,t=lane%4;

 uint4 rega[6];uint32_t regs[6];
 #pragma unroll
 for(int z=0;z<6;z++){
  int k=z;
  int kb=row/16*24+group*6+k;
  uint4& q=rega[k];
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(q.x),"=r"(q.y),"=r"(q.z),"=r"(q.w):"l"(a.x+kb*512+lane*16):"memory");
  asm volatile("ld.global.u32 %0,[%1];":"=r"(regs[k]):"l"(a.xs+kb*64+(g+(t%2)*8)*4):"memory");
 }
 float acc[6][4]={};
 #pragma unroll
 for(int k=0;k<6;k++){
  int kb=group*6+k;
  uint4 q=rega[k];uint32_t a0=q.x,a1=q.y,a2=q.z,a3=q.w;
  #pragma unroll
  for(int j1=0;j1<6;j1++){
   int j=j1%2*3+j1/2;uint4 v=rd.w[k][j/2];uint2 sc=rd.sf[k][j/2];
   mma4(acc[j],a0,a1,a2,a3,j%2?v.z:v.x,j%2?v.w:v.y,regs[k],j%2?sc.y:sc.x);
  }
 }
 // All operands have been consumed. Reuse their shared allocation for the
 // original four ordered K-partials; nothing is written to global scratch.
 float* partial=(float*)storage;

 int local=threadIdx.x%64;
 auto* values=reinterpret_cast<float2*>(partial);
 #pragma unroll
 for(int j=0;j<6;j++)for(int u=0;u<2;u++){
  int owner=(j%2)*2+u,ind=j/2;
   values[((group*4+owner)*3+ind)*64+local]=make_float2(acc[j][u*2],acc[j][u*2+1]);
 }
 __syncthreads();
 float sm[3][2]={};
 #pragma unroll
 for(int u=0;u<4;u++){
  #pragma unroll
  for(int z=0;z<3;z++){
   float2 v=values[((u*4+group)*3+z)*64+local];
   sm[z][0]=__fadd_rn(sm[z][0],v.x);sm[z][1]=__fadd_rn(sm[z][1],v.y);
  }
 }
 #pragma unroll
 for(int z=0;z<3;z++){
  int rr=g+(group%2)*8,cc=warp*8+(2*z+(group/2))*16+t*2;
  float s0=sm[z][0],s1=sm[z][1];
  int rowout=row+rr,c=col+cc;float scale=epi_scale;
  __nv_bfloat162 v=__floats2bfloat162_rn(__fmul_rn(s0,scale),__fmul_rn(s1,scale));
  v=__hadd2(v,epi_bias[z]);
  *reinterpret_cast<__nv_bfloat162*>(a.qkv+c/1536*48*1536+rowout*1536+c%1536)=rowout<M?v:__floats2bfloat162_rn(0.f,0.f);
 }
}

__device__ void projection_o_prefetched(AttentionArgs a,int task,uint8_t* storage,float epi_scale,__nv_bfloat162 epi_bias0,__nv_bfloat162 epi_res){
 constexpr int P=32,N=1536;int row=task/48*16,col=task%48*32;
 auto&p=*(BulkOperands<P>*)storage; int lane=threadIdx.x%32,group=threadIdx.x/64,warp=(threadIdx.x/32)%2,g=lane/4,t=lane%4;

 uint4 rega[6];uint32_t regs[6];
 #pragma unroll
 for(int z=0;z<6;z++){
  int k=5-z;
  int kb=row/16*24+group*6+k;
  uint4& q=rega[k];
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(q.x),"=r"(q.y),"=r"(q.z),"=r"(q.w):"l"(a.aq+kb*512+lane*16):"memory");
  asm volatile("ld.global.u32 %0,[%1];":"=r"(regs[k]):"l"(a.as+kb*64+(g+(t%2)*8)*4):"memory");
 }
 __pipeline_wait_prior(0);__syncthreads();
 float acc[2][4]={};
 #pragma unroll
 for(int k=0;k<6;k++){
  int kb=group*6+k;
  uint4 q=rega[k];uint32_t a0=q.x,a1=q.y,a2=q.z,a3=q.w;
  #pragma unroll
  for(int j=0;j<2;j++){
   int nr=warp*8+j*16+g;unsigned br=warp*8+j*16+lane%8,bc=((lane/8)%2)*16^((br&4)*4),ba=__cvta_generic_to_shared(p.w[kb]+br*32+bc);
   uint32_t b0,b1;asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];":"=r"(b0),"=r"(b1):"r"(ba));
   mma4(acc[j],a0,a1,a2,a3,b0,b1,regs[k],ld32(p.ws[kb]+nr*4));
  }
 }
 // All operands have been consumed. Reuse their shared allocation for the
 // original four ordered K-partials; nothing is written to global scratch.
 float* partial=(float*)storage;
 #pragma unroll
 for(int j=0;j<2;j++)for(int z=0;z<4;z+=2){
  int rr=g+z/2*8,cc=warp*8+j*16+t*2;
  *reinterpret_cast<float2*>(partial+(group*16+rr)*32+(cc^((rr&3)*8)))=make_float2(acc[j][z],acc[j][z+1]);
 }
 __syncthreads();
 for(int i=threadIdx.x*2;i<16*32;i+=512){
  float s0=0,s1=0;int rr=i/32,cc=i%32;
  #pragma unroll
  for(int k=0;k<4;k++){float2 v=*reinterpret_cast<float2*>(partial+(k*16+rr)*32+(cc^((rr&3)*8)));s0=__fadd_rn(s0,v.x);s1=__fadd_rn(s1,v.y);}
  int rowout=row+rr,c=col+cc;float scale=epi_scale;
  __nv_bfloat162 v=__floats2bfloat162_rn(__fmul_rn(s0,scale),__fmul_rn(s1,scale));
  v=__hadd2(v,epi_bias0);
  if(rowout<M){v=__hadd2(v,epi_res);*reinterpret_cast<__nv_bfloat162*>(a.out+rowout*1536+c)=v;}
 }
 __syncthreads();
}

__device__ void projection_parallel_o(AttentionArgs a,int task,uint8_t* storage){
 constexpr int P=32,N=1536;int row=task/48*16,col=task%48*32;
 auto&p=*(BulkOperands<P>*)storage;float epi_scale=*a.og;__nv_bfloat162 epi_bias[1];
 #pragma unroll
 for(int ei=0;ei<1;ei++){int ec=col+(int(threadIdx.x)*2+ei*512)%32;epi_bias[ei]=*reinterpret_cast<const __nv_bfloat162*>(a.ob+ec);}
int er=row+int(threadIdx.x)*2/32,ec=col+int(threadIdx.x)*2%32;__nv_bfloat162 epi_res=er<M?*reinterpret_cast<const __nv_bfloat162*>(a.residual+er*1536+ec):__floats2bfloat162_rn(0.f,0.f);

 for(int i=threadIdx.x;i<24*32;i+=256){int kb=i/32,r=(i%32)/2,b=i%2*16;__pipeline_memcpy_async(p.x[kb]+r*32+(b^((r&4)*4)),a.aq+(row/16*24+kb)*512+r*32+(b^((r&4)*4)),16);}
 for(int i=threadIdx.x;i<24*16;i+=256){int kb=i/16,r=i%16;__pipeline_memcpy_async(p.xs[kb]+r*4,a.as+(row/16*24+kb)*64+r*4,4);}
 __pipeline_commit();__pipeline_wait_prior(0);__syncthreads();
 int lane=threadIdx.x%32,group=threadIdx.x/64,warp=(threadIdx.x/32)%2,g=lane/4,t=lane%4;
 float acc[2][4]={};
 #pragma unroll
 for(int k=0;k<6;k++){
  int kb=group*6+k;
  unsigned ar=lane%16,ac=(lane/16)*16^((ar&4)*4),addr=__cvta_generic_to_shared(p.x[kb]+ar*32+ac);
  uint32_t a0,a1,a2,a3;asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(a0),"=r"(a1),"=r"(a2),"=r"(a3):"r"(addr));
  #pragma unroll
  for(int j=0;j<2;j++){
   int nr=warp*8+j*16+g;unsigned br=warp*8+j*16+lane%8,bc=((lane/8)%2)*16^((br&4)*4),ba=__cvta_generic_to_shared(p.w[kb]+br*32+bc);
   uint32_t b0,b1;asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];":"=r"(b0),"=r"(b1):"r"(ba));
   mma4(acc[j],a0,a1,a2,a3,b0,b1,ld32(p.xs[kb]+(g+(t%2)*8)*4),ld32(p.ws[kb]+nr*4));
  }
 }
 // All operands have been consumed. Reuse their shared allocation for the
 // original four ordered K-partials; nothing is written to global scratch.
 __syncthreads();float* partial=(float*)storage;
 #pragma unroll
 for(int j=0;j<2;j++)for(int z=0;z<4;z+=2){
  int rr=g+z/2*8,cc=warp*8+j*16+t*2;
  *reinterpret_cast<float2*>(partial+(group*16+rr)*32+(cc^((rr&3)*8)))=make_float2(acc[j][z],acc[j][z+1]);
 }
 __syncthreads();
 for(int i=threadIdx.x*2;i<16*32;i+=512){
  float s0=0,s1=0;int rr=i/32,cc=i%32;
  #pragma unroll
  for(int k=0;k<4;k++){float2 v=*reinterpret_cast<float2*>(partial+(k*16+rr)*32+(cc^((rr&3)*8)));s0=__fadd_rn(s0,v.x);s1=__fadd_rn(s1,v.y);}
  int rowout=row+rr,c=col+cc;float scale=epi_scale;
  __nv_bfloat162 v=__floats2bfloat162_rn(__fmul_rn(s0,scale),__fmul_rn(s1,scale));
  v=__hadd2(v,epi_bias[i/512]);
  if(rowout<M){v=__hadd2(v,epi_res);*reinterpret_cast<__nv_bfloat162*>(a.out+rowout*1536+c)=v;}
 }
 __syncthreads();
}

template<bool OUTPUT> __device__ void projection_after_weights(AttentionArgs a,int task,uint8_t* storage){
 
 if constexpr(OUTPUT){projection_parallel_o(a,task,storage);return;}
 constexpr int N=OUTPUT?1536:4608,P=OUTPUT?32:96,J=(P+63)/64;
 int row=task/(N/P)*16,col=task%(N/P)*P;
 const uint8_t*x=OUTPUT?a.aq:a.x,*xs=OUTPUT?a.as:a.xs,*w=OUTPUT?a.ow:a.qw,*ws=OUTPUT?a.ows:a.qws;
 auto&p=*(BulkOperands<P>*)storage;int lane=threadIdx.x%32,warp=threadIdx.x/32,g=lane/4,t=lane%4;
 for(int i=threadIdx.x;i<24*32;i+=256){int kb=i/32,r=(i%32)/2,b=i%2*16;__pipeline_memcpy_async(p.x[kb]+r*32+(b^((r&4)*4)),x+(row+r)*768+kb*32+b,16);}

 for(int i=threadIdx.x;i<24*16;i+=256){int kb=i/16,r=i%16;__pipeline_memcpy_async(p.xs[kb]+r*4,xs+sfidx(row+r,kb*4,96),4);}

 __pipeline_commit();__pipeline_wait_prior(0);__syncthreads();
 float sum[J][4]={},acc[J][4]={};
 #pragma unroll 6
 for(int kb=0;kb<24;kb++){
  unsigned ar=lane%16,ac=(lane/16)*16^((ar&4)*4),addr=__cvta_generic_to_shared(p.x[kb]+ar*32+ac);
  uint32_t a0,a1,a2,a3;asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(a0),"=r"(a1),"=r"(a2),"=r"(a3):"r"(addr));
  #pragma unroll
  for(int j=0;j<J;j++)if(warp*8+j*64<P){
   int nr=warp*8+j*64+g;unsigned br=warp*8+j*64+lane%8,bc=((lane/8)%2)*16^((br&4)*4),ba=__cvta_generic_to_shared(p.w[kb]+br*32+bc);
   uint32_t b0,b1;asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];":"=r"(b0),"=r"(b1):"r"(ba));
   mma4(acc[j],a0,a1,a2,a3,b0,b1,ld32(p.xs[kb]+(g+(t%2)*8)*4),ld32(p.ws[kb]+nr*4));
   if(kb%6==5)for(int z=0;z<4;z++){sum[j][z]=__fadd_rn(sum[j][z],acc[j][z]);acc[j][z]=0;}
  }
 }
 float global=OUTPUT?*a.og:*a.qg;const auto*bias=OUTPUT?a.ob:a.qb;
 #pragma unroll
 for(int j=0;j<J;j++)if(warp*8+j*64<P){
  #pragma unroll
  for(int z=0;z<4;z++){
   int r=row+g+(z/2)*8,c=col+warp*8+j*64+t*2+z%2;
   float v=bf(__fmul_rn(sum[j][z],global));v=bf(__fadd_rn(v,__bfloat162float(bias[c])));
   if constexpr(OUTPUT){if(r<M)a.out[r*1536+c]=__float2bfloat16_rn(__fadd_rn(v,__bfloat162float(a.residual[r*1536+c])));}
   else a.qkv[(c/1536)*48*1536+r*1536+c%1536]=__float2bfloat16_rn(r<M?v:0.f);
  }
 }
}

template<int BN>__device__ void preload_cross(AttentionArgs a,int task,uint8_t*storage){
 constexpr int C=1536;int head=task%32;
 struct __align__(16) QOperands {uint8_t a[24*16*32];uint8_t w[24*48*32];uint8_t as[24*16*4];uint8_t ws[24*48*4];};
 union Work{QOperands projection;};auto&work=*(Work*)storage;
 const uint8_t*QW=a.qw,*QWS=a.qws;
 if(threadIdx.x==0)prep_proj<48,1>(work.projection.w,work.projection.ws,QW,QWS,head*48,storage+76352+BN*96);
}
struct __align__(128) HeadWeights {uint8_t w[4][1024],ws[4][128];};
struct __align__(128) HeadActivations {uint8_t x[4][512],xs[4][64];};
struct __align__(128) BulkHeadStorage {HeadWeights weight[8];uint64_t bar;HeadActivations pipe[8];float partial[8][16*32];};
__device__ void head_bulk_wait(BulkHeadStorage&s){
 if(!threadIdx.x){unsigned b=__cvta_generic_to_shared(&s.bar);asm volatile("{.reg .pred p;HB: mbarrier.try_wait.parity.shared.b64 p,[%0],0; @!p bra HB;}"::"r"(b):"memory");}
 __syncthreads();
}

__device__ void preload_head(const uint8_t* ow,int task,uint8_t*storage){
 if(threadIdx.x==0){auto&s=*(BulkHeadStorage*)storage;unsigned b=__cvta_generic_to_shared(&s.bar);
  asm volatile("mbarrier.init.shared.b64 [%0],1;"::"r"(b):"memory");
  asm volatile("fence.proxy.async.shared::cta;":::"memory");
  asm volatile("mbarrier.arrive.expect_tx.shared.b64 _,[%0],36864;"::"r"(b):"memory");
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1],36864,[%2];"::"r"(unsigned(__cvta_generic_to_shared(s.weight))),"l"(ow+(task%48)*36864),"r"(b):"memory");
 }
}

struct CrossQVec {uint4 w[24];uint2 sf[24];};
template<int START,int END>__device__ __forceinline__ void pre_cross_qvec(AttentionArgs a,int task,CrossQVec&rr){
 int warp=threadIdx.x/32,lane=threadIdx.x%32;
 if(warp<3){
  #pragma unroll
  for(int k=START;k<END;k++){
   int b=((task%32*3+warp)*24+k);
   auto*pw=a.qw+(b*32+lane)*16;
   auto*ps=a.qws+(b*8+lane/4)*8;
   auto&w=rr.w[k];auto&sf=rr.sf[k];
   asm volatile("ld.global.v4.u32 {%0,%1,%2,%3},[%4];":"=r"(w.x),"=r"(w.y),"=r"(w.z),"=r"(w.w):"l"(pw):"memory");asm volatile("ld.global.v2.u32 {%0,%1},[%2];":"=r"(sf.x),"=r"(sf.y):"l"(ps):"memory");
  }
 }
}
template<int BN,bool DEBUG>
__device__ void cross_after_norm(CrossQVec&rr,const uint8_t* X,const uint8_t* XS,const uint8_t* QW,const uint8_t* QWS,
 const float* QG,const __nv_bfloat16* QB,const __nv_bfloat16* K,const __nv_bfloat16* V,
 const int* indices,const uint8_t* W,const uint8_t* WS,float* partial,
 __nv_bfloat16* debug_att,uint8_t* debug_q,uint8_t* debug_s,__nv_bfloat16* debug_projection,float* debug_raw,int M,int NK,int NV,float scaling,int task,uint8_t* storage,uint8_t* global_q,uint8_t* global_s){
 constexpr int D=48,H=32,C=1536,DN=1536;
 int head=task%32,mb=(task/32)*16,db=0;
 int lane=threadIdx.x%32,warp=threadIdx.x/32,g=lane/4,t=lane%4;
 struct __align__(16) OWeights {uint8_t q[DN*32];uint8_t s[DN*4];};
 struct __align__(16) QOperands {uint8_t a[24*16*32];uint8_t w[24*48*32];uint8_t as[24*16*4];uint8_t ws[24*48*4];};
 union Work {QOperands projection;OWeights weights;};

 constexpr int NC=2,NW=6/NC,STEP=8;
 float early_qscale=*QG;__nv_bfloat162 epib[NC];
 #pragma unroll
 for(int j=0;j<NC;j++)if(warp<NW)epib[j]=*reinterpret_cast<const __nv_bfloat162*>(QB+head*48+(warp+j*NW)*8+t*2);
 Work& work=*(Work*)storage;
 __nv_bfloat16* values=(__nv_bfloat16*)(storage+sizeof(Work));
 __nv_bfloat16* vvalues=(__nv_bfloat16*)(storage+76352);
 float* prob=(float*)(values+BN*48);
 __nv_bfloat16* query=(__nv_bfloat16*)(storage+76352+BN*96+16);
 uint8_t* aq=(uint8_t*)(prob+16*BN);
 uint8_t* ascale=aq+16*32;
 // Both Q and K stay BF16 for native QK MMA. Scaling follows the FP32 dot.
 // Preload the small index list once; reuse addresses for both K and V.
 // The independent loads precede cp.async issuance rather than serializing
 // each copy iteration behind a fresh global index fetch.
 // Full Q operands fit exactly in the later O-weight region (55,296B).
 // A is shared by all Q-projection warps, rather than loaded repeatedly.
 #pragma unroll
 for(int i=threadIdx.x;i<24*32;i+=256){
  auto addr=__cvta_generic_to_shared(work.projection.a+i*16);
  asm volatile("cp.async.cg.shared.global [%0],[%1],16;"::"r"(unsigned(addr)),"l"(X+mb/16*24*512+i*16):"memory");
 }
 if(threadIdx.x<96){
  int i=threadIdx.x*16;__pipeline_memcpy_async(work.projection.as+i,XS+(mb/16*1536)+i,16);
 }
 __pipeline_commit();
 __pipeline_wait_prior(0);
 __syncthreads(); // Q operands and K are visible; V remains independent.
 // Native Q projection consumes current encoded hidden state from shared storage.
 // K waits in disjoint storage until Q is ready; V is deferred until K is released.
 float qacc[NC][4]={};
 if(warp<NW){
 #pragma unroll
 for(int first=0;first<24;first+=STEP){
  uint32_t av[STEP][4],asv[STEP],bv[STEP][NC][2],bsv[STEP][NC];
  #pragma unroll
  for(int z=0;z<STEP;z++){
   int kb=first+z;
   unsigned ar=lane%16,ac=lane/16*16^((ar&4)*4),aa=__cvta_generic_to_shared(work.projection.a+kb*512+ar*32+ac);
   asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(av[z][0]),"=r"(av[z][1]),"=r"(av[z][2]),"=r"(av[z][3]):"r"(aa));
   asv[z]=ld32(work.projection.as+(kb*16+g+(t%2)*8)*4);
   #pragma unroll
   for(int j=0;j<NC;j++){
    uint4 w=rr.w[kb];bv[z][j][0]=j?w.z:w.x;bv[z][j][1]=j?w.w:w.y;bsv[z][j]=j?rr.sf[kb].y:rr.sf[kb].x;
   }
  }
  #pragma unroll
  for(int z=0;z<STEP;z++)for(int j=0;j<NC;j++)mma4(qacc[j],av[z][0],av[z][1],av[z][2],av[z][3],bv[z][j][0],bv[z][j][1],asv[z],bsv[z][j]);
 }
 #pragma unroll
 for(int j=0;j<NC;j++)for(int u=0;u<2;u++){
  int col=(warp+j*NW)*8+t*2;
  float x0=__fmul_rn(qacc[j][2*u],early_qscale),x1=__fmul_rn(qacc[j][2*u+1],early_qscale);
  auto pair=__hadd2(__floats2bfloat162_rn(x0,x1),epib[j]);
  *reinterpret_cast<__nv_bfloat162*>(query+(g+8*u)*64+(col^((g&7)*8)))=pair;
 }
 }
 asm volatile("fence.proxy.async.shared::cta;":::"memory");
 __pipeline_wait_prior(0);
 __syncthreads();
 preload_head(W,task%3*48+task/3,storage);
 float score_mma[(BN+63)/64][4]={};
 #pragma unroll
 for(int kk=0;kk<48;kk+=16){
  unsigned ar=lane%16,ac=(kk+lane/16*8)^((ar&7)*8),addr=__cvta_generic_to_shared(query+ar*64+ac);
  uint32_t a0,a1,a2,a3;asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(a0),"=r"(a1),"=r"(a2),"=r"(a3):"r"(addr));
  #pragma unroll
  for(int j=0;j<(BN+63)/64;j++){
   if(warp*8+j*64<BN){
   unsigned br=warp*8+j*64+lane%8,bc=(kk+lane/8%2*8)^((br&1)*8),ba=__cvta_generic_to_shared(values+br*48+bc);
   uint32_t b0,b1;asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];":"=r"(b0),"=r"(b1):"r"(ba));
   mma_bf16(score_mma[j],a0,a1,a2,a3,b0,b1);
   }
  }
 }

 #pragma unroll
 for(int j=0;j<(BN+63)/64;j++){
  int col=warp*8+j*64+t*2;
  if(col<BN){
  prob[pidx(g,col,BN)]=__fmul_rn(score_mma[j][0],0.14433756729740646f);
  prob[pidx(g,col+1,BN)]=__fmul_rn(score_mma[j][1],0.14433756729740646f);
  prob[pidx(g+8,col,BN)]=__fmul_rn(score_mma[j][2],0.14433756729740646f);
  prob[pidx(g+8,col+1,BN)]=__fmul_rn(score_mma[j][3],0.14433756729740646f);
  }
 }
 __syncthreads(); // every QK consumer has released key storage
 auto*pairs=reinterpret_cast<uint32_t*>(storage+40960);
 float score2[2][BN/32],peak[2]={-INFINITY,-INFINITY},sums[2]={};
 #pragma unroll
 for(int z=0;z<BN/32;z++)for(int u=0;u<2;u++){
  float sc=lane+z*32<NV?prob[pidx(warp+u*8,lane+z*32,BN)]:-INFINITY;
  score2[u][z]=sc;peak[u]=fmaxf(peak[u],sc);
 }
 #pragma unroll
 for(int d=16;d;d/=2)for(int u=0;u<2;u++)peak[u]=fmaxf(peak[u],__shfl_xor_sync(0xffffffff,peak[u],d));
 #pragma unroll
 for(int z=0;z<BN/32;z++)for(int u=0;u<2;u++){
   float sc=__expf(score2[u][z]-peak[u]);score2[u][z]=sc;sums[u]=__fadd_rn(sums[u],sc);
 }
 #pragma unroll
 for(int d=16;d;d/=2)for(int u=0;u<2;u++)sums[u]=__fadd_rn(sums[u],__shfl_xor_sync(0xffffffff,sums[u],d));
 #pragma unroll
 for(int u=0;u<2;u++){
  int row=warp+u*8;float sum=sums[u];
  #pragma unroll
  for(int z=0;z<BN/32;z++){
    float v=corrected_div(score2[u][z],sum,__fdividef(1.f,sum));
    uint32_t hi=tf32(v),lo=tf32(__fsub_rn(v,__uint_as_float(hi)));
    int id=pidx(row,lane+z*32,BN);
    prob[id]=__uint_as_float(hi);pairs[id]=lo;
   }
  }
 __pipeline_wait_prior(0); // wait V, allow the later O-weight group to overlap PV
 __syncthreads(); // all V producers are complete before PV
 if(warp<3){
  float pv[2][4]={};
  pv_16<BN>(prob,pairs,vvalues,pv,lane,warp);
  int l=lane%4,cg=warp,c=head*48+cg*16;
  #pragma unroll
  for(int u=0;u<2;u++){
   int r=mb+g+u*8;
   float vals[4],am=0;
   #pragma unroll
   for(int j=0;j<4;j++){
    vals[j]=bf(pv[j/2][u*2+j%2]);
    am=fmaxf(am,fabsf(vals[j]));
   }
  am=fmaxf(am,__shfl_xor_sync(0xffffffff,am,2,4));
  am=fmaxf(am,__shfl_xor_sync(0xffffffff,am,1,4));
  __nv_fp8_e4m3 sf(fminf(__fmul_rn(am,1.f/6.f),448.f));float denom=(float)sf;denom=denom==0.f?1.f:denom;
  float inv=__fdividef(1.f,denom);
  uint16_t b0=fp4_pair(corrected_div(vals[0],denom,inv),corrected_div(vals[1],denom,inv));
  uint16_t b1=fp4_pair(corrected_div(vals[2],denom,inv),corrected_div(vals[3],denom,inv));
   if(!l)global_s[(head*48+r)*4+cg]=sf.__x;
   auto dst=global_q+(head*48+r)*32+cg*8;
   dst[l]=b0;dst[l+4]=b1;
  }
 }
 if(threadIdx.x>=192 && threadIdx.x<208){
  int r=mb+threadIdx.x-192;
  global_s[(head*48+r)*4+3]=0;
  *reinterpret_cast<uint64_t*>(global_q+(head*48+r)*32+24)=0;
 }
}



__device__ void head_after_weights(AttentionArgs a,int task,uint8_t* storage){
 auto&s=*(HeadStorage*)storage;int row=task/48*16,col=task%48*32;
 int lane=threadIdx.x%32,warp=threadIdx.x/32,g=lane/4,t=lane%4;auto&p=s.pipe[warp];float total[2]={};
 for(int round=0;round<4;round++){
 int h=round*8+warp;
 __pipeline_memcpy_async(p.x[round]+lane*16,a.aq+(h*48+row)*32+lane*16,16);
 if(lane<4)__pipeline_memcpy_async(p.xs[round]+lane*16,a.as+(h*48+row)*4+lane*16,16);
 __pipeline_commit();
}
 for(int round=0;round<4;round++){
  if(round<3)__pipeline_wait_prior(3-round);else __pipeline_wait_prior(0);__syncwarp();
  unsigned ar=lane%16,ac=(lane/16)*16;unsigned addr=__cvta_generic_to_shared(p.x[round]+ar*32+ac);
  uint32_t a0,a1,a2,a3;asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(a0),"=r"(a1),"=r"(a2),"=r"(a3):"r"(addr));
  uint32_t sa=ld32(p.xs[round]+(g+(t%2)*8)*4);
  for(int j=0;j<4;j++){
   float acc[4]={};int nr=j*8+g;unsigned br=j*8+lane%8,bc=((lane/8)%2)*16^((br&4)*4),ba=__cvta_generic_to_shared(p.w[round]+br*32+bc);
   uint32_t b0,b1;asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];":"=r"(b0),"=r"(b1):"r"(ba));
   mma4(acc,a0,a1,a2,a3,b0,b1,sa,ld32(p.ws[round]+nr*4));
   int c=j*8+t*2;s.partial[warp][g*32+c]=acc[0];s.partial[warp][g*32+c+1]=acc[1];s.partial[warp][(g+8)*32+c]=acc[2];s.partial[warp][(g+8)*32+c+1]=acc[3];
  }
  __syncthreads();
  for(int w=0;w<8;w++)for(int z=0;z<2;z++)total[z]=__fadd_rn(total[z],s.partial[w][threadIdx.x*2+z]);
  __syncthreads();
 }
 for(int z=0;z<2;z++){
  int flat=threadIdx.x*2+z,r=row+flat/32,c=col+flat%32;
  if(r<M){float v=bf(__fmul_rn(total[z],*a.og));v=bf(__fadd_rn(v,__bfloat162float(a.ob[c])));a.out[r*K+c]=__float2bfloat16_rn(__fadd_rn(v,__bfloat162float(a.residual[r*K+c])));}
 }
}

__device__ void await_ready(int*p,int target){
 if(!threadIdx.x){cuda::atomic_ref<int,cuda::thread_scope_device> r(*p);while(r.load(cuda::memory_order_acquire)<target)__nanosleep(16);}
 __syncthreads();
}
__device__ void notify_ready(int*p){
 __syncthreads();
 if(!threadIdx.x){asm volatile("red.release.gpu.global.add.u32 [%0], 1;"::"l"(p):"memory");}
 __syncthreads();
}
__device__ void publish_ka(int*p){
 __syncthreads();
 if(!threadIdx.x){asm volatile("red.release.gpu.global.add.u32 [%0], 1;"::"l"(p):"memory");}
 }
__device__ void head_once_after_weights(AttentionArgs a,int task,uint8_t* storage){
  unsigned rr0=task/48*16+threadIdx.x/16,cc0=task%48*32+threadIdx.x%16*2;
  uint32_t eb,er=0;float eg;
  asm volatile("ld.global.u32 %0,[%1];":"=r"(eb):"l"(a.ob+cc0):"memory");
  if(rr0<M)asm volatile("ld.global.u32 %0,[%1];":"=r"(er):"l"(a.residual+rr0*K+cc0):"memory");
  asm volatile("ld.global.f32 %0,[%1];":"=f"(eg):"l"(a.og):"memory");
 auto&s=*(BulkHeadStorage*)storage;int row=task/48*16,col=task%48*32;
 int lane=threadIdx.x%32,warp=threadIdx.x/32,g=lane/4,t=lane%4;auto&p=s.pipe[warp];
 for(int round=0;round<4;round++){
  int h=round*8+warp;
  __pipeline_memcpy_async(p.x[round]+lane*16,a.aq+(h*48+row)*32+lane*16,16);
  if(lane<4)__pipeline_memcpy_async(p.xs[round]+lane*16,a.as+(h*48+row)*4+lane*16,16);
  __pipeline_commit();
 }
 head_bulk_wait(s);float acc[4][4][4]={};
 #pragma unroll
 for(int round=0;round<4;round++){
  if(round<3)__pipeline_wait_prior(3-round);else __pipeline_wait_prior(0);__syncwarp();
  unsigned ar=lane%16,ac=lane/16*16,aa=__cvta_generic_to_shared(p.x[round]+ar*32+ac);
  uint32_t a0,a1,a2,a3;asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(a0),"=r"(a1),"=r"(a2),"=r"(a3):"r"(aa));
  uint32_t sa=ld32(p.xs[round]+(g+(t%2)*8)*4);
  #pragma unroll
  for(int h=0;h<2;h++){
   unsigned br=h*16+lane%8+lane/16*8,bc=(lane/8%2)*16^((br&4)*4),ba=__cvta_generic_to_shared(s.weight[warp].w[round]+br*32+bc);
   uint32_t b0,b1,b2,b3;
   asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(b0),"=r"(b1),"=r"(b2),"=r"(b3):"r"(ba));
   mma4(acc[round][h*2],a0,a1,a2,a3,b0,b1,sa,ld32(s.weight[warp].ws[round]+(h*16+g)*4));
   mma4(acc[round][h*2+1],a0,a1,a2,a3,b2,b3,sa,ld32(s.weight[warp].ws[round]+(h*16+8+g)*4));
  }
 }
 // Reuse operands only after every warp has consumed all four rounds.
 __syncthreads();float* partial=(float*)storage;
 #pragma unroll
 for(int round=0;round<4;round++)for(int j=0;j<4;j++)for(int z=0;z<4;z+=2){
  int h=round*8+warp,r=g+z/2*8,c=j*8+t*2;
  *reinterpret_cast<float2*>(partial+(h*16+r)*32+(c^((r&3)*8)))=make_float2(acc[round][j][z],acc[round][j][z+1]);
 }
 __syncthreads();
 float total0=0,total1=0;
 #pragma unroll
 for(int head=0;head<32;head++){
  float2 v=*reinterpret_cast<float2*>(partial+head*512+(threadIdx.x/16)*32+((threadIdx.x%16*2)^(((threadIdx.x/16)&3)*8)));
  total0=__fadd_rn(total0,v.x);total1=__fadd_rn(total1,v.y);
 }
 int i=threadIdx.x*2,rr=row+i/32,cc=col+i%32;
 if(rr<M){
  float scale=eg;__nv_bfloat162 v=__floats2bfloat162_rn(__fmul_rn(total0,scale),__fmul_rn(total1,scale));
  v=__hadd2(v,*reinterpret_cast<const __nv_bfloat162*>(&eb));
  v=__hadd2(v,*reinterpret_cast<const __nv_bfloat162*>(&er));
  *reinterpret_cast<__nv_bfloat162*>(a.out+rr*K+cc)=v;
 }
}

__device__ __forceinline__ int axidx(int row,int byte){
 return (row/16*24+byte/32)*512+((row%8)*4+(byte%16)/4)*16+((row%16/8)+(byte%32/16)*2)*4+byte%4;
}
template<bool DEBUG=false>__device__ void norm_self_prefetched(AttentionArgs a,int row,float*scratch,const NormPrepared&prepared){
 const int tid=threadIdx.x%128;auto*x=const_cast<uint8_t*>(a.x);auto*s=const_cast<uint8_t*>(a.xs);
 if(row>=M){
  if(row<PM)for(int i=tid;i<K/2;i+=128)x[axidx(row,i)]=0;
  if(tid<K/16)s[nsidx(row,tid)]=0;
  return;
 }
 float values[16],centered[16],sum;
 #pragma unroll
 for(int half=0;half<2;half++){
  int c=tid*8+half*1024;uint4 raw=c<K?*reinterpret_cast<const uint4*>(a.residual+row*K+c):make_uint4(0,0,0,0);
  const __nv_bfloat16* vals=reinterpret_cast<const __nv_bfloat16*>(&raw);
  #pragma unroll
  for(int j=0;j<8;j++)values[half*8+j]=__bfloat162float(vals[j]);
 }
 const uint4*scales=prepared.scales;const uint4*shifts=prepared.shifts;
 sum=values[0];
 #pragma unroll
 for(int j=1;j<16;j++)sum=__fadd_rn(sum,values[j]);
 float mean=full_div(sum128(sum,scratch));
 float vv[16];
 #pragma unroll
 for(int j=0;j<16;j++){int col=tid*8+j%8+(j/8)*1024;centered[j]=__fsub_rn(values[j],mean);vv[j]=col<K?__fmul_rn(centered[j],centered[j]):0;}
 sum=vv[0];
 #pragma unroll
 for(int j=1;j<16;j++)sum=__fadd_rn(sum,vv[j]);
 float inv=triton_rsqrt(__fadd_rn(full_div(sum128(sum,scratch+4)),a.eps));
 #pragma unroll
 for(int half=0;half<2;half++){
  float y[8],am=0;
  #pragma unroll
  for(int j=0;j<8;j++){int c=tid*8+half*1024+j; y[j]=__fmul_rn(centered[half*8+j],inv); if(c<K){y[j]=__fmul_rn(y[j],__fadd_rn(1.f,__bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&scales[half])[j])));y[j]=__fadd_rn(y[j],__bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&shifts[half])[j]));}am=fmaxf(am,fabsf(y[j]));}
  am=fmaxf(am,__shfl_xor_sync(0xffffffff,am,1));
  __nv_fp8_e4m3 sf(fminf(__fmul_rn(am,1.f/6.f),448.f));float denom=(float)sf;denom=denom==0?1.f:denom;
  int col=tid*8+half*1024;
  uint32_t packed=0;
  #pragma unroll
  for(int j=0;j<4;j++)packed|=uint32_t(fp4_pair(__fmul_rn(y[j*2],__fdividef(1.f,denom)),__fmul_rn(y[j*2+1],__fdividef(1.f,denom))))<<(8*j);
  if(col<K){
   *reinterpret_cast<uint32_t*>(x+axidx(row,col/2))=packed;
   if(tid%2==0)s[nsidx(row,col/16)]=sf.__x;
   if constexpr(DEBUG)for(int j=0;j<8;j++)a.partial[row*K+col+j]=y[j];
  }
 }
}
__global__ void self_overlap(AttentionArgs a){
 extern __shared__ __align__(16) uint8_t storage[];__shared__ __align__(16) float scratch[16];
 SelfVecQ rq;int pt=int(blockIdx.x)-14;int proj=(pt/3%16+pt%3*16+(pt/48)*48);int*ready=a.smids;
 int epoch=0;if(!threadIdx.x)epoch=++ready[320+blockIdx.x];
 
 if(pt>=0&&pt<144)fetchSelfVecQ<0,5>(a,proj,rq);
float epi_scale=*a.qg;__nv_bfloat162 epi_bias[3];
 #pragma unroll
 for(int ei=0;ei<3;ei++)if(pt>=0&&pt<144){int group=threadIdx.x/64,warp=threadIdx.x/32%2,z=ei;int ec=proj%48*96+warp*8+(2*z+(group/2))*16+threadIdx.x%4*2;epi_bias[ei]=*reinterpret_cast<const __nv_bfloat162*>(a.qb+ec);} NormPrepared prepared;if(blockIdx.x<24)prefetch_norm(a,prepared);
 if constexpr(USE_PDL){cudaTriggerProgrammaticLaunchCompletion();cudaGridDependencySynchronize();}
 if(blockIdx.x<24){norm_self_prefetched(a,blockIdx.x*2+threadIdx.x/128,scratch+8*(threadIdx.x/128),prepared);notify_ready(ready+(blockIdx.x/8)*1);}
 if(pt>=0&&pt<144)fetchSelfVecQ<5,6>(a,proj,rq);
 if(pt>=0&&pt<144){
  await_ready(ready+(proj/48)*1,8*epoch);
  projection_parallel_qkv(epi_scale,epi_bias,rq,a,proj,storage);
  // One 96-column tile contains two heads. All Q/K/V row groups: 9 producers.
  notify_ready(ready+96+(proj%16)*4);
 }
 if(blockIdx.x>=96&&blockIdx.x<170)preload_projection<true>(a,blockIdx.x-26,storage);
 if(blockIdx.x<96){
  await_ready(ready+96+((blockIdx.x%32)/2)*4,9*epoch);
  self_attention_task<64,true>(a,blockIdx.x,storage);
  notify_ready(ready+224+(blockIdx.x/32)*32);
 }
 if(blockIdx.x>=26&&blockIdx.x<170){

  int ot=int(blockIdx.x)-26,orow=ot/48*16+int(threadIdx.x)/16,ocol=ot%48*32+int(threadIdx.x)%16*2;
  float oscale=*a.og;__nv_bfloat162 obias=*reinterpret_cast<const __nv_bfloat162*>(a.ob+ocol),ores=orow<M?*reinterpret_cast<const __nv_bfloat162*>(a.residual+orow*1536+ocol):__floats2bfloat162_rn(0.f,0.f);
  await_ready(ready+224+((blockIdx.x-26)/48)*32,32*epoch);
  projection_o_prefetched(a,blockIdx.x-26,storage,oscale,obias,ores);
 }
}
__device__ void cross_await_ready(int*p,int target){
 if(!threadIdx.x){cuda::atomic_ref<int,cuda::thread_scope_device> r(*p);while(r.load(cuda::memory_order_acquire)<target)__nanosleep(16);}
 __syncthreads();
}
__device__ void cross_notify_ready(int*p){
 __syncthreads();
 if(!threadIdx.x){asm volatile("red.release.gpu.global.add.u32 [%0], 1;"::"l"(p):"memory");}
 __syncthreads();
}
template<int BN>__global__ void cross_overlap(AttentionArgs a){
 extern __shared__ __align__(16) uint8_t storage[];__shared__ __align__(16) float scratch[16];int*ready=a.smids;int ct=int(blockIdx.x)-26;
 // Only lane zero of warp zero checks readiness. No other lane reads epoch.
 int epoch=0;if(!threadIdx.x)epoch=++ready[320+blockIdx.x];
 CrossQVec rr;
 if(ct>=0&&ct<96)pre_cross_qvec<0,24>(a,ct,rr);
 NormPrepared prepared;if(blockIdx.x<24)prefetch_norm(a,prepared);
 if constexpr(USE_PDL){cudaTriggerProgrammaticLaunchCompletion();cudaGridDependencySynchronize();}
 if(blockIdx.x<24){norm_row_prefetched(a,blockIdx.x*2+threadIdx.x/128,scratch+8*(threadIdx.x/128),prepared);cross_notify_ready(ready+(blockIdx.x/8)*1);}
 if(ct>=0&&ct<96){
   constexpr int D=48;int head=ct%32,NV=a.nv;
   auto*K=a.k;auto*V=a.v;
   auto*values=reinterpret_cast<__nv_bfloat16*>(storage+55296);
   auto*vvalues=reinterpret_cast<__nv_bfloat16*>(storage+76352);
  constexpr int COPIES=BN/32;
 int offsets[COPIES];int col=(threadIdx.x%8)*8;
 #pragma unroll
 for(int it=0;it<COPIES;it++){
  int key=threadIdx.x/8+it*32;
  offsets[it]=key<NV?(head*BN+key)*D+col:0;
 }
 #pragma unroll
 for(int it=0;it<COPIES;it++){
  int key=threadIdx.x/8+it*32;bool valid=key<NV && col<D;
  if(col<D)asm volatile("cp.async.cg.shared.global [%0],[%1],16,%2;"::"r"(unsigned(__cvta_generic_to_shared(values+key*48+(col^((key&1)*8))))),"l"(valid?K+offsets[it]:K),"r"(valid?16:0):"memory");
 }
 __pipeline_commit();
 #pragma unroll
 for(int it=0;it<COPIES;it++){
  int key=threadIdx.x/8+it*32;bool valid=key<NV && col<D;
  if(col<D)asm volatile("cp.async.cg.shared.global [%0],[%1],16,%2;"::"r"(unsigned(__cvta_generic_to_shared(vvalues+key*48+(col^((key&1)*8))))),"l"(valid?V+offsets[it]:V),"r"(valid?16:0):"memory");
 }
 __pipeline_commit();
 }
 if(ct>=0&&ct<96){
  pre_cross_qvec<24,24>(a,ct,rr);
  cross_await_ready(ready+(ct/32)*1,8*epoch);
  cross_after_norm<BN,false>(rr,a.x,a.xs,a.qw,a.qws,a.qg,a.qb,a.k,a.v,a.indices,a.ow,a.ows,a.partial,nullptr,nullptr,nullptr,nullptr,nullptr,M,a.nk,a.nv,0,ct,storage,a.aq,a.as);
  cross_notify_ready(ready+224+(ct/32)*32);
 }
 if(blockIdx.x>=26){
  int task=ct%3*48+ct/3;if(ct>=96)preload_head(a.ow,task,storage);
  cross_await_ready(ready+224+(task/48)*32,32*epoch);
  head_once_after_weights(a,task,storage);
 }
}
template<int BN>int launch_cross_overlap(AttentionArgs a,cudaStream_t st){
 constexpr int shared=76352+BN*48*2+2064;auto e=cudaFuncSetAttribute(cross_overlap<BN>,cudaFuncAttributeMaxDynamicSharedMemorySize,shared);if(e)return e;

 cudaLaunchConfig_t cfg{};cfg.gridDim=170;cfg.blockDim=256;cfg.dynamicSmemBytes=shared;cfg.stream=st;
 cudaLaunchAttribute attr{};attr.id=cudaLaunchAttributeProgrammaticStreamSerialization;attr.val.programmaticStreamSerializationAllowed=1;
 if constexpr(USE_PDL){cfg.attrs=&attr;cfg.numAttrs=1;}
 return cudaLaunchKernelEx(&cfg,cross_overlap<BN>,a);

}
extern "C" int run_cross(AttentionArgs a,int full,uint64_t stream){if(!full)return run_cross_previous(a,full,stream);return a.nv<=32?launch_cross_overlap<32>(a,(cudaStream_t)stream):launch_cross_overlap<128>(a,(cudaStream_t)stream);}
extern "C" int run_self(AttentionArgs a,int full,uint64_t stream){if(!full)return run_self_previous(a,full,stream);auto e=cudaFuncSetAttribute(self_overlap,cudaFuncAttributeMaxDynamicSharedMemorySize,97000);if(e)return e;
cudaLaunchConfig_t cfg{};cfg.gridDim=170;cfg.blockDim=256;cfg.dynamicSmemBytes=97000;cfg.stream=(cudaStream_t)stream;
cudaLaunchAttribute attr{};attr.id=cudaLaunchAttributeProgrammaticStreamSerialization;attr.val.programmaticStreamSerializationAllowed=1;
if constexpr(USE_PDL){cfg.attrs=&attr;cfg.numAttrs=1;}
return cudaLaunchKernelEx(&cfg,self_overlap,a);
}
