#define PREF 2
#include <cuda_runtime.h>
#include <cuda/atomic>

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_pipeline_primitives.h>
#include <stdint.h>
#include <math.h>

#ifndef SLOTS
#define SLOTS 2
#endif
#ifndef NW
#define NW 4
#endif
#ifndef THREADS
#define THREADS 256
#endif
constexpr int RR=4/(THREADS/32/NW),NN=8/NW;
struct alignas(128) Storage {uint8_t a[SLOTS][4096],b[SLOTS][4096];};
__device__ unsigned addr(const void*p){return __cvta_generic_to_shared(p);}
__device__ int sw(int r,int k){return r*64+(k^(((r>>1)&3)*16));}
__device__ void cop(uint8_t*d,const uint8_t*z,int n){
 asm volatile("cp.async.cg.shared.global [%0],[%1],16;"::"r"(addr(d)),"l"(z):"memory");
}
__device__ void load(Storage&s,int slot,int kt,int row,int col,const uint8_t*x,const uint8_t*w){
 int tid=threadIdx.x%THREADS;
 for(int i=tid;i<256;i+=THREADS){int rr=i/4,cc=i%4*16;cop(s.a[slot]+rr*64+cc,x+(row/64*64+kt)*4096+rr*64+cc,16);}
 for(int i=tid;i<256;i+=THREADS){int rr=i/4,cc=i%4*16;cop(s.b[slot]+rr*64+cc,w+(col/64*16*4+kt)*4096+rr*64+cc,16);}
 __pipeline_commit();
}
__device__ void mma(float*d,uint32_t*a,uint32_t*b){asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]));}
__device__ float hf(float x){return __half2float(__float2half_rn(x));}
#define TM 64
__device__ void load_u(Storage&s,int slot,int kt,int row,int col,const uint8_t*x,const uint8_t*w){
 for(int i=threadIdx.x%THREADS;i<TM*4;i+=THREADS){int r=i/4,k=i%4*16;
  cop(s.a[slot]+sw(r,k),x+(row+r)*1024+kt*64+k,16);
 }
 for(int i=threadIdx.x%THREADS;i<256;i+=THREADS){int r=i/4,k=i%4*16;
  cop(s.b[slot]+(r*64+k),w+(kt*64+col/64)*4096+(r*64+k),16);
 }
 __pipeline_commit();
}

__global__ __launch_bounds__(1024,1)
void vit_ffn(const uint8_t*input,const uint8_t*wu,const float*sx,const float*su,const half*bu,const uint8_t* table,
 uint8_t*intermediate,const uint8_t*wd,const float*sa,const float*sd,const half*bd,const half*residual,half*y,unsigned* signals){
 extern __shared__ __align__(128) unsigned char memory[];
 int group=threadIdx.x/THREADS;
 Storage&s=((Storage*)memory)[group];
 int row=blockIdx.x*64,lane=threadIdx.x%32,warp=threadIdx.x%THREADS/32,g=lane/4,t=lane%4;
 int task=blockIdx.x+8*blockIdx.y;
 unsigned epoch=0;
 if(threadIdx.x==0)epoch=++signals[128+task];
 {
 int col=(blockIdx.y*4+group)*64;
 const uint8_t*x=input,*w=wu;const float*xs=sx,*ws=su;const half*bias=bu;
 {
  int u=threadIdx.x%THREADS;
  for(int z=0;z<SLOTS;z++){
    for(int i=u;i<256;i+=THREADS){
     int rr=i/4,cc=i%4*16;
     cop(s.b[z]+(rr*64+cc),w+(z*64+col/64)*4096+(rr*64+cc),16);
    }
    __pipeline_commit();
  }
  cudaGridDependencySynchronize();cudaTriggerProgrammaticLaunchCompletion();
  for(int z=0;z<SLOTS;z++){
   for(int i=u;i<256;i+=THREADS){int rr=i/4,cc=i%4*16;cop(s.a[z]+sw(rr,cc),x+(row+rr)*1024+z*64+cc,16);}
   __pipeline_commit();
  }
 }
 float d[RR][NN][4]={};
 #pragma unroll 16
 for(int kt=0;kt<16;kt++){
  if(kt<16-SLOTS+1)__pipeline_wait_prior(SLOTS-1);
  else if(SLOTS>=4 && kt==13)__pipeline_wait_prior(2);
  else if(SLOTS>=3 && kt==14)__pipeline_wait_prior(1);
  else __pipeline_wait_prior(0);
  asm volatile("bar.sync %0,256;"::"r"(1+group):"memory");int slot=kt%SLOTS;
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
  asm volatile("bar.sync %0,256;"::"r"(1+group):"memory");if(kt+SLOTS<16)load_u(s,slot,kt+SLOTS,row,col,x,w); else {int z=slot;
  for(int ii=threadIdx.x%THREADS;ii<256;ii+=THREADS){int rr=ii/4,cc=ii%4*16;
  cop(s.b[z]+rr*64+cc,(wd+group*16*4096)+((blockIdx.y*64)/64*16*4+z)*4096+rr*64+cc,16);}
 }

  #pragma unroll
  for(int k=0;k<2;k++)for(int j=0;j<NN;j++)for(int i=0;i<RR;i++)mma(d[i][j],ar[k][i],br[k][j]);
 }
 float scale=__fmul_rn(*xs,*ws),qscale=1.0f;
 unsigned bits[RR][NN][4],codes[RR][NN][4];
 #pragma unroll
 for(int i=0;i<RR;i++)for(int j=0;j<NN;j++)for(int z=0;z<4;z+=2){
  int cc=col+warp%NW*(64/NW)+j*8+t*2;
  half2 rounded=__floats2half2_rn(__fmul_rn(d[i][j][z],scale),__fmul_rn(d[i][j][z+1],scale));
  half2 biased=__hadd2(rounded,*(const half2*)(bias+cc));
  bits[i][j][z]=__half_as_ushort(biased.x);
  bits[i][j][z+1]=__half_as_ushort(biased.y);
  #pragma unroll
  for(int idx=z;idx<=z+1;idx++){
   unsigned code;const uint16_t*ptr=(const uint16_t*)table+(bits[i][j][idx]>>3);
   asm volatile("ld.global.u16 %0,[%1];":"=r"(code):"l"(ptr));codes[i][j][idx]=code;
  }
 }
 #pragma unroll
 for(int i=0;i<RR;i++)for(int j=0;j<NN;j++)for(int zz=0;zz<4;zz+=2){
  unsigned packed=0;
  int rr=(warp/NW*RR+i)*16+g+zz/2*8,cc=warp%NW*(64/NW)+j*8+t*2;
  #pragma unroll
  for(int z=zz;z<zz+2;z++){
  unsigned code=codes[i][j][z],bitsv=bits[i][j][z];
  uint8_t q=((code+((code<<(8-(bitsv&7)))&256))>>8)^((bitsv==0x7c00u)?128u:0u);
  packed|=unsigned(q)<<((z&1)*8);
  }
  *(uint16_t*)(((uint8_t*)&s)+rr*64+(cc^((rr&7)*8)))=packed;
 }
 asm volatile("bar.sync %0,256;"::"r"(1+group):"memory");
 uint4 v;
 #pragma unroll
 for(int p=0;p<2;p++){
 int idx=(threadIdx.x%THREADS)*2+p,sr=idx/8,sc=idx%8*8;
 ((uint2*)&v)[p]=*(uint2*)((uint8_t*)&s+sr*64+(sc^(((sr&7)*8)^(((sr>>1)&3)*16))));
 }
 ((uint4*)(intermediate+(row/64*64+col/64)*4096))[threadIdx.x%THREADS]=v;
 }
 __syncthreads();
 if(!threadIdx.x){
  cuda::atomic_ref<unsigned,cuda::thread_scope_device> ctr(signals[blockIdx.x*16]);
  asm volatile("red.release.gpu.global.add.u32 [%0], 1;"::"l"(signals+blockIdx.x*16):"memory");
 }
 int col=blockIdx.y*64;
 const uint8_t*x=intermediate+group*16*4096,*w=wd+group*16*4096;
 const float*xs=sa,*ws=sd;const half*bias=bd;
 if(!threadIdx.x){
  cuda::atomic_ref<unsigned,cuda::thread_scope_device> ctr(signals[blockIdx.x*16]);
  while(int(ctr.load(cuda::memory_order_acquire)-epoch*16)<0)asm volatile("":::"memory");
 }
 __syncthreads();
 for(int z=0;z<SLOTS;z++){
  for(int ii=threadIdx.x%THREADS;ii<256;ii+=THREADS){int rr=ii/4,cc=ii%4*16;
  if(z>=PREF)cop(s.b[z]+rr*64+cc,w+(col/64*16*4+z)*4096+rr*64+cc,16);
  cop(s.a[z]+rr*64+cc,x+(row/64*64+z)*4096+rr*64+cc,16);}
  __pipeline_commit();
 }
 float d[RR][NN][4]={};
 #pragma unroll 16
 for(int kt=0;kt<16;kt++){
  if(kt<16-SLOTS+1)__pipeline_wait_prior(SLOTS-1);
  else if(SLOTS>=4 && kt==13)__pipeline_wait_prior(2);
  else if(SLOTS>=3 && kt==14)__pipeline_wait_prior(1);
  else __pipeline_wait_prior(0);
  asm volatile("bar.sync %0,256;"::"r"(1+group):"memory");int slot=kt%SLOTS;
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
  asm volatile("bar.sync %0,256;"::"r"(1+group):"memory");if(kt+SLOTS<16)load(s,slot,kt+SLOTS,row,col,x,w);
  #pragma unroll
  for(int k=0;k<2;k++)for(int j=0;j<NN;j++)for(int i=0;i<RR;i++)mma(d[i][j],ar[k][i],br[k][j]);
 }
 float scale=__fmul_rn(*xs,*ws);
 asm volatile("bar.sync %0,256;"::"r"(1+group):"memory");float*tmp=(float*)&s;
 #pragma unroll
 for(int i=0;i<RR;i++)for(int j=0;j<NN;j++)for(int z=0;z<4;z+=2){
  int rr=(warp/NW*RR+i)*16+g+z/2*8,cc=warp%NW*(64/NW)+j*8+t*2;
  *(float2*)(tmp+rr*64+(cc^((rr&7)*4)))=make_float2(d[i][j][z],d[i][j][z+1]);
 }
 constexpr int BLOCKS=256/THREADS;
 uint2 residuals[BLOCKS],biases[BLOCKS];
 #pragma unroll
 for(int step=0;step<BLOCKS;step++){
  int idx=threadIdx.x*4+step*THREADS*16,sr=idx/64,sc=idx%64;
  residuals[step]=*(const uint2*)(residual+(row+sr)*1024+col+sc);
  biases[step]=*(const uint2*)(bias+col+sc);
 }
 __syncthreads();
 #pragma unroll
 for(int step=0;step<BLOCKS;step++){
  int idx=threadIdx.x*4+step*THREADS*16,sr=idx/64,sc=idx%64;
  float total[4]={};uint2 result;
  #pragma unroll
  for(int part=0;part<4;part++){
   float4 v=*(float4*)((float*)(((Storage*)memory)+part)+sr*64+(sc^((sr&7)*4)));
   #pragma unroll
   for(int z=0;z<4;z++)total[z]=__fadd_rn(total[z],((float*)&v)[z]);
  }
  #pragma unroll
  for(int z=0;z<4;z+=2){
   half2 prod=__floats2half2_rn(__fmul_rn(total[z],scale),__fmul_rn(total[z+1],scale));
   half2 bv=((half2*)&biases[step])[z/2],rv=((half2*)&residuals[step])[z/2];
   ((half2*)&result)[z/2]=__hadd2(__hadd2(prod,bv),rv);
  }
  *(uint2*)(y+(row+sr)*1024+col+sc)=result;
 }
}
extern "C" int run_ffn(const uint8_t*x,const uint8_t*wu,const float*sx,const float*su,const half*bu,const uint8_t*table,
 uint8_t*temp,const uint8_t*wd,const float*sa,const float*sd,const half*bd,const half*r,half*y,unsigned*signals,uint64_t stream){
 auto e=cudaFuncSetAttribute(vit_ffn,cudaFuncAttributeMaxDynamicSharedMemorySize,sizeof(Storage)*4);if(e)return e;
 cudaLaunchConfig_t cfg{};cfg.gridDim=dim3(8,16);cfg.blockDim=1024;cfg.stream=(cudaStream_t)stream;cfg.dynamicSmemBytes=sizeof(Storage)*4;
 cudaLaunchAttribute attr{};attr.id=cudaLaunchAttributeProgrammaticStreamSerialization;attr.val.programmaticStreamSerializationAllowed=1;cfg.attrs=&attr;cfg.numAttrs=1;
 return cudaLaunchKernelEx(&cfg,vit_ffn,x,wu,sx,su,bu,table,temp,wd,sa,sd,bd,r,y,signals);
}
