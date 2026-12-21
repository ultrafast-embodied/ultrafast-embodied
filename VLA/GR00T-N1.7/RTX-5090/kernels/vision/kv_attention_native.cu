#define BM 64
#define NT 128
#define Q_DIRECT 1
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_pipeline_primitives.h>
#include <stdint.h>
#include <math.h>
__device__ int sw(int r,int c,int ld){return r*ld+(c^((r&7)*8));}
__device__ int sp(int r,int c){return r*128+(c^((r&7)*4));}
__device__ unsigned addr(const void*p){return __cvta_generic_to_shared(p);}
__device__ void mma(float*d,uint32_t*a,uint32_t b0,uint32_t b1){asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));}
__device__ float ex2(float x){float y;asm("ex2.approx.ftz.f32 %0,%1;":"=f"(y):"f"(x));return y;}

struct alignas(128) Shared{
 half keys[8192],values[8192],second[8192];
};
__device__ __forceinline__ void transfer(half*dst,const half*src){
 #pragma unroll
 for(int i=threadIdx.x;i<128*8;i+=NT){
  int rr=i/8,c=i%8*8;
  __pipeline_memcpy_async(dst+sw(rr,c,64),src+i*8,16);
 }
}
__device__ __forceinline__ uint32_t pack(float x,float y){
 half2 p=__floats2half2_rn(x,y);
 return *reinterpret_cast<uint32_t*>(&p);
}
__global__ __launch_bounds__(NT) void attention_rows(const half*Q,const half*K,const half*V,const float*S,uint8_t*Y){
 __shared__ Shared sm;
 int tid=threadIdx.x,lane=tid%32,warp=tid/32,g=lane/4,t=lane%4,head=blockIdx.x,row=blockIdx.y*BM;
 Q+=head*256*64;K+=head*256*64;V+=head*256*64;
 float inv=__fdividef(1.f,*S);
 transfer(sm.keys,K+8192);__pipeline_commit();
 transfer(sm.values,V+8192);
 uint32_t query[4][4];
#if Q_DIRECT
 #pragma unroll
 for(int ki=0;ki<4;ki++){
  #pragma unroll
  for(int i=0;i<4;i++){
   int rr=row+warp*16+g+(i%2)*8,c=ki*16+(i/2)*8+t*2;
   query[ki][i]=*reinterpret_cast<const uint32_t*>(Q+rr*64+c);
  }
 }
 __pipeline_commit();__pipeline_wait_prior(1);__syncthreads();
#else
 #pragma unroll
 for(int i=tid;i<BM*8;i+=NT){
  int rr=i/8,c=i%8*8;
  __pipeline_memcpy_async(sm.values+sw(rr,c,64),Q+row*64+i*8,16);
 }
 __pipeline_commit();__pipeline_wait_prior(0);__syncthreads();
 #pragma unroll
 for(int ki=0;ki<4;ki++){
  unsigned p=addr(sm.values+sw(warp*16+lane%16,ki*16+lane/16*8,64));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(query[ki][0]),"=r"(query[ki][1]),"=r"(query[ki][2]),"=r"(query[ki][3]):"r"(p));
 }
 __syncthreads();
#endif
 cudaTriggerProgrammaticLaunchCompletion();
 float oldmax[2]={-INFINITY,-INFINITY},sum[2]={},out[8][4]={};
 #pragma unroll 2
 for(int block=1;block>=0;block--){
  if(block==0){__pipeline_wait_prior(0);__syncthreads();}
  if(!block){transfer(sm.values,V);__pipeline_commit();}
  float score[16][4]={};
  #pragma unroll
  for(int ki=0;ki<4;ki++){
   #pragma unroll
   for(int n=0;n<16;n+=2){
    uint32_t b[4];unsigned p=addr((block==1?sm.keys:sm.second)+sw((n+lane/16)*8+lane%8,ki*16+lane/8%2*8,64));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(b[0]),"=r"(b[1]),"=r"(b[2]),"=r"(b[3]):"r"(p));
    mma(score[n],query[ki],b[0],b[1]);mma(score[n+1],query[ki],b[2],b[3]);
   }
  }
  if(block==1){transfer(sm.second,K);__pipeline_commit();}

  // Four lanes own a whole row. Each lane retains the original pair/sum order.
  uint32_t prob[8][4];
  #pragma unroll
  for(int rr=0;rr<2;rr++){
   float maxv[8];
   #pragma unroll
   for(int z=0;z<8;z++)maxv[z]=oldmax[rr];
   #pragma unroll
   for(int n=0;n<16;n++){
    maxv[n%8]=fmaxf(maxv[n%8],fmaxf(score[n][2*rr],score[n][2*rr+1]));
   }
   #pragma unroll
   for(int stride=8/2;stride;stride>>=1)for(int z=0;z<stride;z++)maxv[z]=fmaxf(maxv[z],maxv[z+stride]);
   float mx=maxv[0];
   mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,2));mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,1));
   float factor=0.125f*1.4426950408889634f,scale=ex2((oldmax[rr]-mx)*factor),scaled=mx*factor;
   #pragma unroll
   for(int n=0;n<16;n++){
    float p0=ex2(score[n][rr*2]*factor-scaled),p1=ex2(score[n][rr*2+1]*factor-scaled);
    sum[rr]=n==0?fmaf(sum[rr],scale,p0):sum[rr]+p0;
    sum[rr]+=p1;
    prob[n/2][(n%2)*2+rr]=pack(p0,p1);
   }
   oldmax[rr]=mx;
   #pragma unroll
   for(int n=0;n<8;n++){out[n][2*rr]*=scale;out[n][2*rr+1]*=scale;}
  }

  if(block==1)__pipeline_wait_prior(1);else __pipeline_wait_prior(0);
  __syncthreads();
  #pragma unroll
  for(int k=0;k<8;k++){
   #pragma unroll
   for(int n=0;n<8;n+=2){
    uint32_t b[4];unsigned vp=addr(sm.values+sw(k*16+lane%16,(n+lane/16)*8,64));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(b[0]),"=r"(b[1]),"=r"(b[2]),"=r"(b[3]):"r"(vp));
    mma(out[n],prob[k],b[0],b[1]);mma(out[n+1],prob[k],b[2],b[3]);
   }
  }
 }
 __syncthreads();uint8_t*tmp=(uint8_t*)&sm;
 #pragma unroll
 for(int rr=0;rr<2;rr++){
  float d=sum[rr];d+=__shfl_xor_sync(0xffffffff,d,2);d+=__shfl_xor_sync(0xffffffff,d,1);
  float scale=__fdiv_rn(1.f,d);
  #pragma unroll
  for(int n=0;n<8;n++){
   float v=__half2float(__float2half_rn(out[n][rr*2]*scale)),w=__half2float(__float2half_rn(out[n][rr*2+1]*scale));
   v=__fmul_rn(v,inv);w=__fmul_rn(w,inv);
   *(uint16_t*)(tmp+(warp*16+g+rr*8)*64+((n*8+t*2)^((g&3)*16)))=__nv_cvt_float2_to_fp8x2(make_float2(v,w),__NV_SATFINITE,__NV_E4M3);
  }
 }
 __syncthreads();
 for(int i=tid;i<BM*4;i+=NT){
  int r=i/4,c=i%4*16;
  *(uint4*)(Y+(head/16*256+row+r)*1024+head%16*64+c)=*(uint4*)(tmp+r*64+(c^((r&3)*16)));
 }

}
extern "C" int run_attention(const half*q,const half*k,const half*v,const float*s,uint8_t*y,uint64_t stream){
 attention_rows<<<dim3(32,256/BM),NT,0,(cudaStream_t)stream>>>(q,k,v,s,y);return cudaGetLastError();
}
