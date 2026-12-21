#define BM 128
#define BN 64
#define WM 32
#define WN 32
#define SL 4
#define UNROLL 4
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>
__device__ void mma8(float*d,uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,uint32_t b0,uint32_t b1){
 asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
 :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
}
#ifndef PIPE_K
#define PIPE_K 64
#endif
__device__ int swizzle(int row,int k){return row*PIPE_K+(k^(((row>>(PIPE_K==32?2:PIPE_K==64?1:0))&(PIPE_K/16-1))*16));}
__device__ unsigned smaddr(const void*p){return __cvta_generic_to_shared(p);}
__device__ void init_bar(uint64_t*p){asm volatile("mbarrier.init.shared.b64 [%0],1;"::"r"(smaddr(p)):"memory");}
__device__ void wait_bar(uint64_t*p,int phase){unsigned ok;do{asm volatile("{.reg .pred p; mbarrier.try_wait.parity.shared.b64 p,[%1],%2; selp.u32 %0,1,0,p;}":"=r"(ok):"r"(smaddr(p)),"r"(phase):"memory");}while(!ok);}
__device__ void bulk(void*d,const void*s,uint64_t*bar,int bytes){asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];"::"r"(smaddr(d)),"l"(s),"r"(bytes),"r"(smaddr(bar)):"memory");}

constexpr int WARPS=(BM/WM)*(BN/WN), THREADS=32*(WARPS+1);
constexpr int RR=WM/16,NN=WN/8, BW=BN/WN;
static_assert(BM%WM==0 && BN%WN==0 && WN%16==0);
struct alignas(128) Pipe{
 uint8_t a[SL][BM*64],b[SL][BN*64];
 uint64_t full[SL],empty[SL];
};
struct Args {
 const uint8_t*x,*w;const float*xs,*s0,*s1,*s2;
 const half*bias;const uint8_t*lut;
 void*y;half*k,*v;
 int m;
};
template<int KIND>
__global__ __launch_bounds__(THREADS) void fp8_tma(Args a,const __grid_constant__ CUtensorMap act) {
 constexpr bool QKV=KIND==0,UP=KIND==1;
 constexpr int K=4096,W=KIND==2?4096:2048, CHUNKS=K/(KIND>=2?256:64),PARTS=QKV?4:1;
 int warp=threadIdx.x/32,lane=threadIdx.x%32,group=blockIdx.z;
 int row=blockIdx.x*BM,col=blockIdx.y*BN;
 extern __shared__ __align__(128) uint8_t memory[];
 auto&p=*(Pipe*)memory;
 if(threadIdx.x==WARPS*32){for(int slot=0;slot<SL;slot++){
  init_bar(p.full+slot);
  asm volatile("mbarrier.init.shared.b64 [%0],%1;"::"r"(smaddr(p.empty+slot)),"n"(WARPS):"memory");
 }asm volatile("fence.proxy.async.shared::cta;":::"memory");}
 __syncthreads();
 if(warp==WARPS) {
  if(!lane){
   asm volatile("fence.mbarrier_init.release.cluster;":::"memory");
   #pragma unroll 4
   for(int step=0;step<CHUNKS;step++){
    int slot=step%SL,kt=group*CHUNKS+step;
    if(step>=SL)wait_bar(p.empty+slot,(step/SL-1)&1);
    unsigned bar=smaddr(p.full+slot);
    asm volatile("mbarrier.arrive.expect_tx.shared.b64 _,[%0],%1;"::"r"(bar),"n"((BM+BN)*64):"memory");
    bulk(p.b[slot],a.w+(blockIdx.y*(K/64)+kt)*(BN*64),p.full+slot,BN*64);
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1,{%2,%3}],[%4];"::"r"(smaddr(p.a[slot])),"l"(&act),"r"(kt*64),"r"(row),"r"(bar):"memory");
   }
  }
  return;
 }
 float sum[RR][NN][4]={};
 #pragma unroll
 for(int part=0;part<PARTS;part++){
  float d[RR][NN][4]={};
  #pragma unroll 4
  for(int chunk=0;chunk<CHUNKS/PARTS;chunk++){
   int t=part*(CHUNKS/PARTS)+chunk,slot=t%SL;
   wait_bar(p.full+slot,(t/SL)&1);
   unsigned ar[2][RR][4],br[2][NN][2];
   #pragma unroll
   for(int k=0;k<2;k++){
    #pragma unroll
    for(int n=0;n<NN;n+=2){
     unsigned b=smaddr(p.b[slot]+swizzle(warp%BW*WN+(n+lane/16)*8+lane%8,k*32+lane/8%2*16));
     asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(br[k][n][0]),"=r"(br[k][n][1]),"=r"(br[k][n+1][0]),"=r"(br[k][n+1][1]):"r"(b));
    }
    #pragma unroll
    for(int i=0;i<RR;i++){
     unsigned b=smaddr(p.a[slot]+swizzle((warp/BW*RR+i)*16+lane%16,k*32+lane/16*16));
     asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(ar[k][i][0]),"=r"(ar[k][i][1]),"=r"(ar[k][i][2]),"=r"(ar[k][i][3]):"r"(b));
    }
   }
   #pragma unroll
   for(int k=0;k<2;k++)for(int i=0;i<RR;i++)for(int j=0;j<NN;j++)mma8(d[i][j],ar[k][i][0],ar[k][i][1],ar[k][i][2],ar[k][i][3],br[k][j][0],br[k][j][1]);
   asm volatile("fence.proxy.async.shared::cta;":::"memory");
   __syncwarp();
   if(!lane)asm volatile("mbarrier.arrive.shared.b64 _,[%0];"::"r"(smaddr(p.empty+slot)):"memory");
  }
  #pragma unroll
  for(int i=0;i<RR;i++)for(int j=0;j<NN;j++)for(int z=0;z<4;z++){
   if(QKV)sum[i][j][z]=__fadd_rn(sum[i][j][z],d[i][j][z]);else sum[i][j][z]=d[i][j][z];
  }
 }
 int comp=col/2048;
 float scale=1.f;
 if(QKV||UP)scale=__fmul_rn(*a.xs,QKV?(comp==0?*a.s0:comp==1?*a.s1:*a.s2):*a.s0);
 #pragma unroll
 for(int i=0;i<RR;i++)for(int n=0;n<NN;n++)for(int z=0;z<2;z++){
  int rr=row+warp/BW*WM+i*16+lane/4+8*z,cc=col+warp%BW*WN+n*8+lane%4*2;
  float x=sum[i][n][z*2],y=sum[i][n][z*2+1];
  if(KIND>=2){
   if(rr<a.m)*(float2*)((float*)a.y+(group*a.m+rr)*W+cc)={x,y};
  }else{
   half2 val=__hadd2(__floats2half2_rn(scale*x,scale*y),*(const half2*)(a.bias+cc));
   if(QKV){
    half* dest=comp==0?(half*)a.y:comp==1?a.k:a.v;
    if(rr<a.m)*(half2*)(dest+((cc%2048/64)*a.m+rr)*64+cc%64)=val;
   }else{
    uint16_t out=uint16_t(a.lut[__half_as_ushort(val.x)]) | (uint16_t(a.lut[__half_as_ushort(val.y)])<<8);
    if(rr<a.m)*(uint16_t*)((uint8_t*)a.y+rr*W+cc)=out;
   }
  }
 }
}
template<int MODE>int launch(Args a,cudaStream_t stream) {
 constexpr int K=4096,W=MODE==2?4096:2048;
 CUtensorMap act{};uint64_t dims[]={K,uint64_t(a.m)},stride[]={K};uint32_t box[]={64,BM},step[]={1,1};
 auto rc=cuTensorMapEncodeTiled(&act,CU_TENSOR_MAP_DATA_TYPE_UINT8,2,(void*)a.x,dims,stride,box,step,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_64B,CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
 if(rc)return int(rc);
 auto e=cudaFuncSetAttribute(fp8_tma<MODE>,cudaFuncAttributeMaxDynamicSharedMemorySize,sizeof(Pipe));if(e)return e;
 fp8_tma<MODE><<<dim3((a.m+BM-1)/BM,W/BN,MODE>=2?4:1),THREADS,sizeof(Pipe),stream>>>(a,act);
 return cudaGetLastError();
}
extern "C" int run_vl(Args a,int kind,uint64_t stream){
 switch(kind){case 2:return launch<2>(a,(cudaStream_t)stream);default:return launch<3>(a,(cudaStream_t)stream);}
}

