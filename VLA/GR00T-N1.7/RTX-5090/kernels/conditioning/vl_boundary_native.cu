// Reduction implementation adapted from PyTorch v2.9.0 (BSD-style license, LICENSE.pytorch).
// Welford reduction order follows PyTorch v2.9.0 layer_norm_kernel.cu.
// Residual addition, FP16 norm output and FP8 input quantization retain their rounding boundaries.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>
struct WD{float mean,sigma2,count;};
__device__ WD online(float v,WD a){float delta=v-a.mean,n=a.count+1.f,m=a.mean+delta*(1.f/n);return{m,a.sigma2+delta*(v-m),n};}
__device__ WD combine(WD b,WD a){
 float d=b.mean-a.mean,n=a.count+b.count,m,v;
 if(n>0){float coef=1.f/n,na=a.count*coef,nb=b.count*coef;m=na*a.mean+nb*b.mean;v=a.sigma2+b.sigma2+d*d*a.count*nb;}
 else{m=0;v=0;}return{m,v,n};
}
__global__ void finish_norm(const float*__restrict__ p,const float*__restrict__ xs,const float*__restrict__ ws,const half*__restrict__ bias,const half*__restrict__ r,const half*__restrict__ w,const half*__restrict__ b,const float*__restrict__ s,uint8_t*q,half*y,int m,float eps){
 constexpr int N=2048;int row=blockIdx.x,tid=threadIdx.x+threadIdx.y*32;__shared__ float buf[6];
 if(row>=m){for(int c=tid;c<N;c+=128)q[row*N+c]=0;return;}
 float vals[4][4];WD wd{0.f,0.f,0.f};
 #pragma unroll
 for(int j=0;j<4;j++){
  int base=(tid+j*128)*4;
  int offset=row*N+base;
  float4 ps[4]={*(const float4*)(p+offset),*(const float4*)(p+m*N+offset),*(const float4*)(p+2*m*N+offset),*(const float4*)(p+3*m*N+offset)};
  uint2 bv=*(const uint2*)(bias+base),rv=*(const uint2*)(r+offset),packed;
  #pragma unroll
  for(int z=0;z<4;z++){
   float v=0.f;
   #pragma unroll
   for(int part=0;part<4;part++)v=__fadd_rn(v,((float*)&ps[part])[z]);
   v=__half2float(__float2half_rn(v*(*xs * *ws)));
   v=__half2float(__float2half_rn(v+__half2float(((half*)&bv)[z])));
   v=__half2float(__float2half_rn(v+__half2float(((half*)&rv)[z])));
   ((half*)&packed)[z]=__float2half_rn(v);vals[j][z]=v;wd=online(v,wd);
  }
  *(uint2*)(y+offset)=packed;

 }
 for(int offset=16;offset>0;offset>>=1){WD other{__shfl_down_sync(0xffffffff,wd.mean,offset),__shfl_down_sync(0xffffffff,wd.sigma2,offset),__shfl_down_sync(0xffffffff,wd.count,offset)};wd=combine(wd,other);}
 for(int offset=2;offset>0;offset/=2){
  if(threadIdx.x==0&&threadIdx.y>=offset&&threadIdx.y<2*offset){int z=threadIdx.y-offset;buf[2*z]=wd.mean;buf[2*z+1]=wd.sigma2;buf[4+z]=wd.count;}
  __syncthreads();
  if(threadIdx.x==0&&threadIdx.y<offset){WD other{buf[2*threadIdx.y],buf[2*threadIdx.y+1],buf[4+threadIdx.y]};wd=combine(wd,other);}
  __syncthreads();
 }
 if(tid==0){buf[0]=wd.mean;buf[1]=wd.sigma2/float(N);}
 __syncthreads();float mean=buf[0],inv=rsqrtf(buf[1]+eps),scale=*s;
 #pragma unroll
 for(int j=0;j<4;j++){
  int base=(tid+j*128)*4;
  uint2 ww=*(const uint2*)(w+base),bb=*(const uint2*)(b+base);uint32_t packed=0;
  #pragma unroll
  for(int z=0;z<4;z++){
   float v=__half2float(((half*)&ww)[z])*(inv*(vals[j][z]-mean))+__half2float(((half*)&bb)[z]);
   v=__half2float(__float2half_rn(v));v=fminf(448.f,fmaxf(-448.f,__fmul_rn(v,__fdividef(1.f,scale))));
   packed|=uint32_t(__nv_fp8_e4m3(v).__x)<<(z*8);
  }
  *(uint32_t*)(q+row*N+base)=packed;

 }
}
extern "C" int run_finish_norm(const float*__restrict__ p,const float*__restrict__ xs,const float*__restrict__ ws,const half*__restrict__ bias,const half*__restrict__ r,const half*__restrict__ w,const half*__restrict__ b,const float*__restrict__ s,uint8_t*q,half*y,int m,float eps,uint64_t stream){
 finish_norm<<<(m+15)/16*16,dim3(32,4),0,(cudaStream_t)stream>>>(p,xs,ws,bias,r,w,b,s,q,y,m,eps);return cudaGetLastError();
}
