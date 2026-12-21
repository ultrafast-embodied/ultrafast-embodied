// Native NVFP4 GEMM. K-major packed weights, vector loads and double buffering.
#include <cuda_runtime.h>
#include <cuda_pipeline_primitives.h>
#include <stdint.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <math.h>
__device__ __forceinline__ int sfidx(int r,int c,int cols){return ((r/128)*((cols+3)/4)+c/4)*512+(r%32)*16+((r%128)/32)*4+c%4;}
__device__ __forceinline__ uint32_t ld32(const uint8_t* p){return *(const uint32_t*)p;}
__device__ __forceinline__ void mma4(float* d,uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,uint32_t b0,uint32_t b1,uint32_t sa,uint32_t sb){
 asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};"
 : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"r"(sa),"r"(sb));
}
struct __align__(16) Pipe {uint8_t a[2][16*32],b[2][64*32],sa[2][16*4],sb[2][64*4];};
template<bool BF16>
__device__ __forceinline__ void stage(Pipe& p,int slot,int kt,const uint8_t* X,const uint8_t* W,const uint8_t* XS,const uint8_t* WS,int row,int col,int M,int N,int K){
 int tid=threadIdx.x;
 if constexpr(!BF16){
 if(tid<32){int r=tid/2,off=tid%2*16;auto dst=p.a[slot]+r*32+(off^((r&4)*4));
  if(row+r<M)__pipeline_memcpy_async(dst,X+(row+r)*(K/2)+kt*32+off,16);else *(uint4*)dst=make_uint4(0,0,0,0);}

 }else if(tid<64){
  int r=tid/4,cg=tid%4;float vals[16],am=0.f;
  #pragma unroll
  for(int i=0;i<16;i++){vals[i]=row+r<M?__bfloat162float(((const __nv_bfloat16*)X)[(row+r)*K+kt*64+cg*16+i]):0.f;am=fmaxf(am,fabsf(vals[i]));}
  __nv_fp8_e4m3 sf(fminf(__fmul_rn(am,1.f/6.f),448.f));float denom=(float)sf;denom=denom==0.f?1.f:denom;
  p.sa[slot][r*4+cg]=sf.__x;
  #pragma unroll
  for(int i=0;i<8;i++){
   unsigned packed=0;
   #pragma unroll
   for(int j=0;j<2;j++){float z=__fdiv_rn(vals[2*i+j],denom),v=fabsf(z);unsigned code=0;
    if(v>.25f)code=1;if(v>=.75f)code=2;if(v>1.25f)code=3;if(v>=1.75f)code=4;if(v>2.5f)code=5;if(v>=3.5f)code=6;if(v>5.f)code=7;
    code|=(__float_as_uint(z)>>28)&8;packed|=code<<(j*4);
   }
   p.a[slot][r*32+((cg*8+i)^((r&4)*4))]=packed;
  }
 }
 int r=tid/2,off=tid%2*16;auto dst=p.b[slot]+r*32+(off^((r&4)*4));
 if(col+r<N)__pipeline_memcpy_async(dst,W+(kt*N+col+r)*32+off,16);else *(uint4*)dst=make_uint4(0,0,0,0);
 if(!BF16 && tid<16){auto dst=p.sa[slot]+tid*4;if(row+tid<M)__pipeline_memcpy_async(dst,XS+sfidx(row+tid,kt*4,K/16),4);else *(uint32_t*)dst=0;}
 if(tid<64){auto dst=p.sb[slot]+tid*4;if(col+tid<N)__pipeline_memcpy_async(dst,WS+(kt*N+col+tid)*4,4);else *(uint32_t*)dst=0;}
 __pipeline_commit();
}
template<bool BF16=false>
__global__ void own_nvfp4_gemm(const uint8_t* X,const uint8_t* W,const uint8_t* XS,const uint8_t* WS,float* Y,int M,int N,int K,int splits){
 __shared__ Pipe p;
 int lane=threadIdx.x%32,warp=threadIdx.x/32,g=lane/4,t=lane%4;
 int row=blockIdx.x*16,col=blockIdx.y*64,begin=blockIdx.z*(K/64/splits),end=begin+K/64/splits;
 float d[2][4]={};stage<BF16>(p,0,begin,X,W,XS,WS,row,col,M,N,K);
 if(begin+1<end)stage<BF16>(p,1,begin+1,X,W,XS,WS,row,col,M,N,K);
 for(int kt=begin;kt<end;kt++){
  if(kt+1<end)__pipeline_wait_prior(1);else __pipeline_wait_prior(0);
  __syncthreads();int s=(kt-begin)%2;
  int lo=t*4^((g&4)*4),hi=(t*4+16)^((g&4)*4);
  uint32_t a0=ld32(p.a[s]+g*32+lo),a1=ld32(p.a[s]+(g+8)*32+lo),a2=ld32(p.a[s]+g*32+hi),a3=ld32(p.a[s]+(g+8)*32+hi);
  uint32_t as=ld32(p.sa[s]+(g+(t%2)*8)*4);
  #pragma unroll
  for(int j=0;j<2;j++){int nr=warp*8+j*32+g;int bl=t*4^((nr&4)*4),bh=(t*4+16)^((nr&4)*4);
   mma4(d[j],a0,a1,a2,a3,ld32(p.b[s]+nr*32+bl),ld32(p.b[s]+nr*32+bh),as,ld32(p.sb[s]+nr*4));}
  __syncthreads();if(kt+2<end)stage<BF16>(p,s,kt+2,X,W,XS,WS,row,col,M,N,K);
 }
 Y+=blockIdx.z*M*N;
 #pragma unroll
 for(int j=0;j<2;j++){int c=col+warp*8+j*32+t*2;
  if(row+g<M){if(c<N)Y[(row+g)*N+c]=d[j][0];if(c+1<N)Y[(row+g)*N+c+1]=d[j][1];}
  if(row+g+8<M){if(c<N)Y[(row+g+8)*N+c]=d[j][2];if(c+1<N)Y[(row+g+8)*N+c+1]=d[j][3];}}
}
__global__ void reduce_nvfp4(const float* partial,float* out,int size,int splits){int i=blockIdx.x*256+threadIdx.x;if(i<size){float x=0;for(int s=0;s<splits;s++)x+=partial[s*size+i];out[i]=x;}}
extern "C" int fp4_gemm(const uint8_t* x,const uint8_t* w,const uint8_t* xs,const uint8_t* ws,float* p,float* y,int m,int n,int k,int splits,uint64_t stream){
 if(k%(64*splits))return (int)cudaErrorInvalidValue;
 own_nvfp4_gemm<false><<<dim3((m+15)/16,(n+63)/64,splits),128,0,(cudaStream_t)stream>>>(x,w,xs,ws,p,m,n,k,splits);
 if(splits>1)reduce_nvfp4<<<(m*n+255)/256,256,0,(cudaStream_t)stream>>>(p,y,m*n,splits);
 return (int)cudaGetLastError();
}

__global__ void finish_nvfp4(const float* p,const float* ag,const float* wg,const __nv_bfloat16* bias,const __nv_bfloat16* residual,__nv_bfloat16* out,int M,int N,int PM,int splits){
 int i=blockIdx.x*256+threadIdx.x;if(i>=M*N)return;float x=0;
 for(int s=0;s<splits;s++)x+=p[s*PM*N+i];
 x=__fmul_rn(x,*ag);x=__fmul_rn(x,*wg);x=__bfloat162float(__float2bfloat16_rn(x));
 if(bias)x=__bfloat162float(__float2bfloat16_rn(x+__bfloat162float(bias[i%N])));
 if(residual)x=x+__bfloat162float(residual[i]);out[i]=__float2bfloat16_rn(x);
}
extern "C" int fp4_project(const uint8_t* x,const uint8_t* w,const uint8_t* xs,const uint8_t* ws,float* p,__nv_bfloat16* y,
 const float* ag,const float* wg,const __nv_bfloat16* bias,const __nv_bfloat16* residual,int m,int n,int k,int pm,int splits,int bf16,uint64_t stream){
 dim3 grid((pm+15)/16,(n+63)/64,splits);
 if(bf16)own_nvfp4_gemm<true><<<grid,128,0,(cudaStream_t)stream>>>(x,w,xs,ws,p,pm,n,k,splits);
 else own_nvfp4_gemm<false><<<grid,128,0,(cudaStream_t)stream>>>(x,w,xs,ws,p,pm,n,k,splits);
 finish_nvfp4<<<(m*n+255)/256,256,0,(cudaStream_t)stream>>>(p,ag,wg,bias,residual,y,m,n,pm,splits);
 return (int)cudaGetLastError();
}
