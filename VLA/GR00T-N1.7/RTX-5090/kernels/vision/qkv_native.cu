#define SLOTS 4
#define NG 3
#define NW 4
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_pipeline_primitives.h>
#include <stdint.h>
#include <math.h>

#ifndef SLOTS
#define SLOTS 4
#endif
#ifndef NW
#define NW 2
#endif
constexpr int RR=4/(8/NW),NN=8/NW;
struct alignas(128) Storage {uint8_t a[SLOTS][4096],b[NG][SLOTS][4096];};
__device__ unsigned addr(const void*p){return __cvta_generic_to_shared(p);}
__device__ int sw(int r,int k){return r*64+(k^(((r>>1)&3)*16));}
__device__ void copy16(void*d,const void*s,int n){asm volatile("cp.async.cg.shared.global [%0],[%1],16;"::"r"(addr(d)),"l"(s):"memory");}
__device__ void load(Storage&s,int slot,int kt,int row,int col,const uint8_t*x,const uint8_t*w){
 for(int i=threadIdx.x%256;i<256;i+=256){int r=i/4,k=i%4*16;
  if(threadIdx.x<256) copy16(s.a[slot]+sw(r,k),x+(row+r)*1024+kt*64+k,16);
  copy16(s.b[threadIdx.x/256][slot]+(threadIdx.x%256)*16,w+(col/64*16+kt)*4096+(threadIdx.x%256)*16,16);
 }
 __pipeline_commit();
}
__device__ void mma(float*d,uint32_t*a,uint32_t*b){asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]));}
__device__ float hf(float x){return __half2float(__float2half_rn(x));}
__global__ __launch_bounds__(256*NG) void vit_qkv_cp(const uint8_t*x,const uint8_t*w,const float*xs,const float*ws,const half*bias,const float*co,const float*si,half*oq,half*ok,half*ov){
 extern __shared__ __align__(128) unsigned char sm[];Storage&s=*(Storage*)sm; int group=threadIdx.x/256,ti=threadIdx.x%256;
 int row=blockIdx.x*64,col=(blockIdx.y+group*(48/NG))*64,lane=threadIdx.x%32,warp=threadIdx.x%256/32,g=lane/4,t=lane%4;
 for(int z=0;z<2;z++){
  copy16(s.b[group][z]+ti*16,w+(col/64*16+z)*4096+ti*16,16);__pipeline_commit();
 }
 cudaGridDependencySynchronize();
 for(int z=0;z<SLOTS-1;z++){
  int r=ti/4,k=ti%4*16;
  if(z>=2)copy16(s.b[group][z]+ti*16,w+(col/64*16+z)*4096+ti*16,16);
  if(group==0)copy16(s.a[z]+sw(r,k),x+(row+r)*1024+z*64+k,16);
  __pipeline_commit();
 }
 float d[RR][NN][4]={};
 _Pragma("unroll 16")
 for(int kt=0;kt<16;kt++){
  if(kt<16-SLOTS+2)__pipeline_wait_prior(SLOTS-2);
  else if(SLOTS>=5 && kt==13)__pipeline_wait_prior(2);
  else if(SLOTS>=4 && kt==14)__pipeline_wait_prior(1);
  else __pipeline_wait_prior(0);
  __syncthreads();int slot=kt%SLOTS;
  if(kt+SLOTS-1<16)load(s,(kt+SLOTS-1)%SLOTS,kt+SLOTS-1,row,col,x,w);
  uint32_t ar[2][RR][4],br[2][NN][2];
  #pragma unroll
  for(int k=0;k<2;k++){
   #pragma unroll
   for(int j=0;j<NN;j+=2){
    unsigned p=addr(s.b[threadIdx.x/256][slot]+sw(warp%NW*(64/NW)+(j+lane/16)*8+lane%8,k*32+lane/8%2*16));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(br[k][j][0]),"=r"(br[k][j][1]),"=r"(br[k][j+1][0]),"=r"(br[k][j+1][1]):"r"(p));
   }
   #pragma unroll
   for(int i=0;i<RR;i++){
    unsigned p=addr(s.a[slot]+sw((warp/NW*RR+i)*16+lane%16,k*32+lane/16*16));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(ar[k][i][0]),"=r"(ar[k][i][1]),"=r"(ar[k][i][2]),"=r"(ar[k][i][3]):"r"(p));
   }
  }


  #pragma unroll
  for(int k=0;k<2;k++)for(int i=0;i<RR;i++)for(int j=0;j<NN;j++)mma(d[i][j],ar[k][i],br[k][j]);
 }


 __syncthreads();half* tmp=(half*)sm+group*4096;float scale=__fmul_rn(*xs,*ws);
 #pragma unroll
 for(int i=0;i<RR;i++)for(int j=0;j<NN;j++)for(int z=0;z<4;z+=2){
  int rr=(warp/NW*RR+i)*16+g+z/2*8,cc=warp%NW*(64/NW)+j*8+t*2+z%2;
  *(half2*)(tmp+rr*64+(cc^((rr&3)*16)))=__hadd2(__floats2half2_rn(__fmul_rn(d[i][j][z],scale),__fmul_rn(d[i][j][z+1],scale)),*(const half2*)(bias+col+cc));
 }
 asm volatile("bar.sync %0,256;"::"r"(1+group):"memory");int component=col/1024;half*dest=component==0?oq:component==1?ok:ov;
 if(component<2){
 #pragma unroll
 for(int i=ti*2;i<2048;i+=512){
  int sr=i/32,cc=i%32,rr=row+sr;
  float2 v=__half22float2(*(half2*)(tmp+sr*64+(cc^((sr&3)*16))));
  float2 p=__half22float2(*(half2*)(tmp+sr*64+((cc+32)^((sr&3)*16))));
  float2 c=*(const float2*)(co+rr*64+cc),sn=*(const float2*)(si+rr*64+cc);
  int off=((rr/256*16+(col%1024)/64)*256+rr%256)*64+cc;
  *(half2*)(dest+off)=__floats2half2_rn(__fadd_rn(__fmul_rn(v.x,c.x),__fmul_rn(-p.x,sn.x)),__fadd_rn(__fmul_rn(v.y,c.y),__fmul_rn(-p.y,sn.y)));
  *(half2*)(dest+off+32)=__floats2half2_rn(__fadd_rn(__fmul_rn(p.x,c.x),__fmul_rn(v.x,sn.x)),__fadd_rn(__fmul_rn(p.y,c.y),__fmul_rn(v.y,sn.y)));
 }
 }else{
 for(int i=ti*8;i<4096;i+=2048){
  int sr=i/64,cc=i%64,rr=row+sr;
  int off=((rr/256*16+(col%1024)/64)*256+rr%256)*64+cc;
  *(uint4*)(dest+off)=*(uint4*)(tmp+sr*64+(cc^((sr&3)*16)));
 }
 }
}
extern "C" int run_qkv(const uint8_t*x,const uint8_t*w,const float*xs,const float*ws,const half*b,const float*c,const float*s,half*q,half*k,half*v,uint64_t stream){
 auto st=cudaFuncSetAttribute(vit_qkv_cp,cudaFuncAttributeMaxDynamicSharedMemorySize,sizeof(Storage));if(st)return st;
 cudaLaunchConfig_t cfg{};cfg.gridDim=dim3(8,48/NG);cfg.blockDim=256*NG;cfg.stream=(cudaStream_t)stream;cfg.dynamicSmemBytes=sizeof(Storage);
 cudaLaunchAttribute attr{};attr.id=cudaLaunchAttributeProgrammaticStreamSerialization;attr.val.programmaticStreamSerializationAllowed=1;cfg.attrs=&attr;cfg.numAttrs=1;
 return cudaLaunchKernelEx(&cfg,vit_qkv_cp,x,w,xs,ws,b,c,s,q,k,v);
}
