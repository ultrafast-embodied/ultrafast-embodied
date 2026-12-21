#define NROWS 4
#define PRE 4
#define TRIGGER 1
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>
__device__ __forceinline__ float allsum(float x){
 #pragma unroll
 for(int i=16;i;i>>=1)x=__fadd_rn(x,__shfl_xor_sync(0xffffffff,x,i));
 return x;
}
__global__ void norm(const half* w,const half* b,const float* s,const half* y,uint8_t*q,float eps){
 int row=blockIdx.x*NROWS+threadIdx.x/32;
 int base=threadIdx.x%32*8;
 float inv;
 uint4 wt[4],bias[4],inp[4];
 asm("rcp.approx.ftz.f32 %0,%1;":"=f"(inv):"f"(*s));
 #if TRIGGER==1
 cudaTriggerProgrammaticLaunchCompletion();
 #endif
 #pragma unroll
 for(int i=0;i<4;i++){
  int col=base+i*256;
  if(i<PRE){
   asm volatile("ld.global.v4.u32 {%0,%1,%2,%3},[%4];":"=r"(wt[i].x),"=r"(wt[i].y),"=r"(wt[i].z),"=r"(wt[i].w):"l"(w+col):"memory");
   asm volatile("ld.global.v4.u32 {%0,%1,%2,%3},[%4];":"=r"(bias[i].x),"=r"(bias[i].y),"=r"(bias[i].z),"=r"(bias[i].w):"l"(b+col):"memory");
  }
 }
 cudaGridDependencySynchronize();
 #if TRIGGER==2
 cudaTriggerProgrammaticLaunchCompletion();
 #endif
 #pragma unroll
 for(int i=0;i<4;i++){
  int col=base+i*256;
  inp[i]=*(const uint4*)(y+row*1024+col);
  if(i>=PRE){wt[i]=*(const uint4*)(w+col);bias[i]=*(const uint4*)(b+col);}
 }
 float v[4][8],p[4];
 #pragma unroll
 for(int i=0;i<4;i++){
  #pragma unroll
  for(int j=0;j<8;j++)v[i][j]=__half2float(((half*)&inp[i])[j]);
  float a=v[i][0];
  #pragma unroll
  for(int j=1;j<8;j++)a=__fadd_rn(a,v[i][j]);
  p[i]=allsum(a);
 }
 float mean=__fadd_rn(__fadd_rn(p[0],p[2]),__fadd_rn(p[1],p[3]))*(1.f/1024);
 #pragma unroll
 for(int i=0;i<4;i++){
  float z[8];
  #pragma unroll
  for(int j=0;j<8;j++){v[i][j]=__fsub_rn(v[i][j],mean);z[j]=__fmul_rn(v[i][j],v[i][j]);}
  float a=z[0];
  #pragma unroll
  for(int j=1;j<8;j++)a=__fadd_rn(a,z[j]);
  p[i]=allsum(a);
 }
 float var=__fadd_rn(__fadd_rn(p[0],p[2]),__fadd_rn(p[1],p[3]))*(1.f/1024),factor;
 asm("rsqrt.approx.ftz.f32 %0,%1;":"=f"(factor):"f"(__fadd_rn(var,eps)));
 #pragma unroll
 for(int m=0;m<4;m++){
  uint2 out={};
  #pragma unroll
  for(int j=0;j<8;j+=2){
   float x[2];
   #pragma unroll
   for(int i=0;i<2;i++)
    x[i]=v[m][j+i]*factor*__half2float(((half*)&wt[m])[j+i])+__half2float(((half*)&bias[m])[j+i]);
   float2 rounded=__half22float2(__floats2half2_rn(x[0],x[1]));
   float u[2]={rounded.x*inv,rounded.y*inv};
   unsigned short z;
   asm("cvt.rn.satfinite.e4m3x2.f32 %0,%2,%1;":"=h"(z):"f"(u[0]),"f"(u[1]));
   ((unsigned short*)&out)[j/2]=z;
  }
  *(uint2*)(q+row*1024+base+m*256)=out;
 }
}
extern "C" int run_norm(const half*w,const half*b,const float*s,const half*y,uint8_t*q,float eps,int pdl,uint64_t stream){
 cudaLaunchConfig_t cfg{};
 cfg.gridDim=128;cfg.blockDim=128;cfg.stream=(cudaStream_t)stream;
 cudaLaunchAttribute att{};att.id=cudaLaunchAttributeProgrammaticStreamSerialization;
 att.val.programmaticStreamSerializationAllowed=1;
 if(pdl){cfg.numAttrs=1;cfg.attrs=&att;}
 return cudaLaunchKernelEx(&cfg,norm,w,b,s,y,q,eps);
}
