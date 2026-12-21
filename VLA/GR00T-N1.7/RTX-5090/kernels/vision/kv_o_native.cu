#define SLOTS 6
#define NW 4
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_pipeline_primitives.h>
#include <stdint.h>
#include <math.h>

#ifndef SLOTS
#define SLOTS 6
#endif
#ifndef NW
#define NW 4
#endif
constexpr int RR=4/(8/NW),NN=8/NW;
struct alignas(128) Storage {uint8_t a[SLOTS][4096],b[SLOTS][4096];};
__device__ unsigned addr(const void*p){return __cvta_generic_to_shared(p);}
__device__ int sw(int r,int k){return r*64+(k^(((r>>1)&3)*16));}
__device__ __forceinline__ void cp(uint8_t*d,const uint8_t*x,int){
   asm volatile("cp.async.cg.shared.global [%0],[%1],16;"::"r"(addr(d)),"l"(x):"memory");
}
__device__ void load(Storage&s,int slot,int kt,int row,int col,const uint8_t*x,const uint8_t*w){
 for(int i=threadIdx.x;i<256;i+=256){int r=i/4,k=i%4*16;
  cp(s.a[slot]+sw(r,k),x+(row+r)*1024+kt*64+k,16);
  cp(s.b[slot]+i*16,w+(col/64*16+kt)*4096+i*16,16);
 }
 __pipeline_commit();
}
__device__ void mma(float*d,uint32_t*a,uint32_t*b){asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]));}
__device__ float hf(float x){return __half2float(__float2half_rn(x));}
__global__ __launch_bounds__(256) void vit_o_cp(const uint8_t*x,const uint8_t*w,const float*xs,const float*ws,const half*bias,const half*residual,half*out){
 __shared__ Storage s;
 int row=blockIdx.x*64,col=blockIdx.y*64,lane=threadIdx.x%32,warp=threadIdx.x/32,g=lane/4,t=lane%4;
 constexpr int PR=4;
 int rd=threadIdx.x/4,kd=threadIdx.x%4*16;
 #pragma unroll
 for(int z=0;z<PR;z++){
  cp(s.b[z]+threadIdx.x*16,w+(col/64*16+z)*4096+threadIdx.x*16,16);
 }
 float scale=__fmul_rn(*xs,*ws);
 half2 bs[NN];
 #pragma unroll
 for(int j=0;j<NN;j++){
  int cc=warp%NW*(64/NW)+j*8+t*2;
  asm volatile("ld.global.u32 %0,[%1];":"=r"(*(uint32_t*)(bs+j)):"l"(bias+col+cc):"memory");
 }
 half2 saved[RR][NN][2];
 #pragma unroll
 for(int i=0;i<RR;i++)for(int j=0;j<NN;j++)for(int m=0;m<2;m++){
  int rr=row+(warp/NW*RR+i)*16+g+8*m,cc=(warp%NW)*(64/NW)+j*8+t*2;
  saved[i][j][m]=*(const half2*)(residual+rr*1024+col+cc);
 }

 cudaGridDependencySynchronize();cudaTriggerProgrammaticLaunchCompletion();
 #pragma unroll
 for(int z=0;z<SLOTS-1;z++){
  cp(s.a[z]+sw(rd,kd),x+(row+rd)*1024+z*64+kd,16);
  if(z>=PR)cp(s.b[z]+threadIdx.x*16,w+(col/64*16+z)*4096+threadIdx.x*16,16);
  __pipeline_commit();
 }

 float d[RR][NN][4]={};
 #pragma unroll 16
 for(int kt=0;kt<16;kt++){
  if(kt<=16-SLOTS+1)__pipeline_wait_prior(SLOTS-2);
  else if(kt==12)__pipeline_wait_prior(3);
  else if(kt==13)__pipeline_wait_prior(2);
  else if(kt==14)__pipeline_wait_prior(1);
  else __pipeline_wait_prior(0);
  __syncthreads();int slot=kt%SLOTS;
  uint32_t ar[2][RR][4],br[2][NN][2];
  #pragma unroll
  for(int k=0;k<2;k++){
   #pragma unroll
   for(int j=0;j<NN;j+=2){
    unsigned p=addr(s.b[slot]+sw(warp%NW*(64/NW)+(j+lane/16)*8+lane%8,k*32+lane/8%2*16));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(br[k][j][0]),"=r"(br[k][j][1]),"=r"(br[k][j+1][0]),"=r"(br[k][j+1][1]):"r"(p));
   }
   #pragma unroll
   for(int i=0;i<RR;i++){
    unsigned p=addr(s.a[slot]+sw((warp/NW*RR+i)*16+lane%16,k*32+lane/16*16));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(ar[k][i][0]),"=r"(ar[k][i][1]),"=r"(ar[k][i][2]),"=r"(ar[k][i][3]):"r"(p));
   }
  }
  if(kt+SLOTS-1<16)load(s,(kt+SLOTS-1)%SLOTS,kt+SLOTS-1,row,col,x,w);
  #pragma unroll
  for(int k=0;k<2;k++)for(int i=0;i<RR;i++)for(int j=0;j<NN;j++)mma(d[i][j],ar[k][i],br[k][j]);
 }




 #pragma unroll
 for(int i=0;i<RR;i++)for(int j=0;j<NN;j++)for(int m=0;m<2;m++){
   int rr=row+(warp/NW*RR+i)*16+g+8*m,cc=(warp%NW)*(64/NW)+j*8+t*2;
   half2 b0=bs[j];
   int off=rr*1024+col+cc;
   half2 res=saved[i][j][m];
   half2 p=__floats2half2_rn(d[i][j][m*2]*scale,d[i][j][m*2+1]*scale);
   *(half2*)(out+off)=__hadd2(__hadd2(p,b0),res);
 }
}
extern "C" int run_o(const uint8_t*x,const uint8_t*w,const float*xs,const float*ws,const half*b,const half*r,half*out,uint64_t stream){
 cudaLaunchConfig_t cfg{};cfg.gridDim=dim3(8,16);cfg.blockDim=256;cfg.stream=(cudaStream_t)stream;
 cudaLaunchAttribute attr{};attr.id=cudaLaunchAttributeProgrammaticStreamSerialization;attr.val.programmaticStreamSerializationAllowed=1;cfg.attrs=&attr;cfg.numAttrs=1;
 return cudaLaunchKernelEx(&cfg,vit_o_cp,x,w,xs,ws,b,r,out);
}
