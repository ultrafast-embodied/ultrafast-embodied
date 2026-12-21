// Two compute warps per 16 query rows. Preserve the original four-lane
// softmax order; share temporary score/probability storage between phases.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_pipeline_primitives.h>
#include <stdint.h>
#include <math.h>
#ifndef BM
#define BM 64
#endif
constexpr int THREADS=BM/16*64;
constexpr int SCORE_BYTES=BM*128*4,QK_BYTES=(BM+128)*64*2;
constexpr int WORK_BYTES=SCORE_BYTES>QK_BYTES?SCORE_BYTES:QK_BYTES;
struct alignas(16) Shared {unsigned char work[WORK_BYTES];half v[128*64];float alpha[BM],inverse[BM];};
__device__ int sw(int r,int c,int ld){return r*ld+(c^((r&7)*8));}
__device__ int sc(int r,int c){return r*128+(c^((r&1)|((r&6)<<2)));}
__device__ unsigned addr(const void*p){return __cvta_generic_to_shared(p);}
__device__ void mma(float*d,uint32_t*a,uint32_t b0,uint32_t b1){asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));}
__device__ float ex2(float x){float y;asm("ex2.approx.ftz.f32 %0,%1;":"=f"(y):"f"(x));return y;}
__global__ __launch_bounds__(THREADS) void vit_attention_parallel(const half*Q,const half*K,const half*V,const float*S,uint8_t*Y,int m){
 __shared__ Shared sm;
 half*qs=(half*)sm.work,*ks=qs+BM*64,*prob=(half*)sm.work;
 float*scores=(float*)sm.work;
 int tid=threadIdx.x,lane=tid%32,warp=tid/32,g=lane/4,t=lane%4;
 int head=blockIdx.y,row=blockIdx.x*BM,rg=warp/2,npart=warp%2;
 Q+=head*m*64;K+=head*m*64;V+=head*m*64;
 float oldmax=-INFINITY,sum=0.f,out[4][4]={};
 for(int block=1;block>=0;block--){
  for(int i=tid;i<BM*8;i+=THREADS){int r=i/8,c=i%8*8;if(row+r<m)__pipeline_memcpy_async(qs+sw(r,c,64),Q+(row+r)*64+c,16);else *(uint4*)(qs+sw(r,c,64))=make_uint4(0,0,0,0);}
  for(int i=tid;i<128*8;i+=THREADS){int r=i/8,c=i%8*8;if(block*128+r<m){__pipeline_memcpy_async(ks+sw(r,c,64),K+(block*128+r)*64+c,16);__pipeline_memcpy_async(sm.v+sw(r,c,64),V+(block*128+r)*64+c,16);}else{*(uint4*)(ks+sw(r,c,64))=make_uint4(0,0,0,0);*(uint4*)(sm.v+sw(r,c,64))=make_uint4(0,0,0,0);}}
  __pipeline_commit();__pipeline_wait_prior(0);__syncthreads();
  float score[8][4]={};
  #pragma unroll
  for(int kk=0;kk<64;kk+=16){
   uint32_t a[4];unsigned qa=addr(qs+sw(rg*16+lane%16,kk+lane/16*8,64));
   asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(a[0]),"=r"(a[1]),"=r"(a[2]),"=r"(a[3]):"r"(qa));
   #pragma unroll
   for(int n=0;n<8;n++){
    uint32_t b0,b1;unsigned ka=addr(ks+sw(npart*64+n*8+lane%8,kk+lane/8%2*8,64));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];":"=r"(b0),"=r"(b1):"r"(ka));mma(score[n],a,b0,b1);
   }
  }
  __syncthreads(); // Release Q and K before the FP32 score alias is written.
  #pragma unroll
  for(int n=0;n<8;n++)for(int j=0;j<4;j++)scores[sc(rg*16+g+j/2*8,npart*64+n*8+t*2+j%2)]=(block*128+npart*64+n*8+t*2+j%2<m)?score[n][j]:-INFINITY;
  __syncthreads();
  float values[16][2];int sr=warp*8+g;
  #pragma unroll
  for(int n=0;n<16;n++)for(int j=0;j<2;j++)values[n][j]=scores[sc(sr,n*8+t*2+j)];
  __syncthreads();
  float mx=oldmax;
  #pragma unroll
  for(int n=0;n<16;n++){mx=fmaxf(mx,values[n][0]);mx=fmaxf(mx,values[n][1]);}
  mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,2));mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,1));
  float factor=0.125f*1.4426950408889634f,alpha=ex2((oldmax-mx)*factor),prev=sum;
  sum*=alpha;float scaled=mx*factor;
  if(!t)sm.alpha[sr]=alpha;
  #pragma unroll
  for(int n=0;n<16;n++){
   float p0=ex2(values[n][0]*factor-scaled),p1=ex2(values[n][1]*factor-scaled);
   sum=n==0?fmaf(prev,alpha,p0):sum+p0;sum=sum+p1;
   *reinterpret_cast<half2*>(prob+sw(sr,n*8+t*2,128))=__floats2half2_rn(p0,p1);
  }
  oldmax=mx;
  __syncthreads();
  #pragma unroll
  for(int n=0;n<4;n++)for(int j=0;j<4;j++)out[n][j]*=sm.alpha[rg*16+g+j/2*8];
  #pragma unroll
  for(int kk=0;kk<128;kk+=16){
   uint32_t a[4];unsigned pa=addr(prob+sw(rg*16+lane%16,kk+lane/16*8,128));
   asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(a[0]),"=r"(a[1]),"=r"(a[2]),"=r"(a[3]):"r"(pa));
   #pragma unroll
   for(int n=0;n<4;n++){
    uint32_t b0,b1;unsigned va=addr(sm.v+sw(kk+lane%16,npart*32+n*8,64));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1},[%2];":"=r"(b0),"=r"(b1):"r"(va));mma(out[n],a,b0,b1);
   }
  }
  __syncthreads();
 }
 float d=sum;d+=__shfl_xor_sync(0xffffffff,d,2);d+=__shfl_xor_sync(0xffffffff,d,1);
 if(!t)sm.inverse[warp*8+g]=__fdiv_rn(1.f,d);
 __syncthreads();float scale=*S;
 #pragma unroll
 for(int n=0;n<4;n++)for(int j=0;j<4;j+=2){
  int rr=rg*16+g+j/2*8,c=npart*32+n*8+t*2+j%2;
  float v=__half2float(__float2half_rn(out[n][j]*sm.inverse[rr]));v=fminf(448.f,fmaxf(-448.f,__fmul_rn(v,__fdividef(1.f,scale))));
  float v1=__half2float(__float2half_rn(out[n][j+1]*sm.inverse[rr]));v1=fminf(448.f,fmaxf(-448.f,__fmul_rn(v1,__fdividef(1.f,scale))));
  if(row+rr<((m+15)/16)*16)*(uint16_t*)(Y+(row+rr)*2048+head*64+c)=row+rr<m?__nv_cvt_float2_to_fp8x2(make_float2(v,v1),__NV_SATFINITE,__NV_E4M3):0;
 }
}
extern "C" int run_attention(const half*q,const half*k,const half*v,const float*s,uint8_t*y,int m,uint64_t stream){
 vit_attention_parallel<<<dim3((m+BM-1)/BM,32),THREADS,0,(cudaStream_t)stream>>>(q,k,v,s,y,m);return cudaGetLastError();
}
