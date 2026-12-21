#include <cuda_runtime.h>
#include <cuda_pipeline_primitives.h>
#include <stdint.h>
#include <cuda_bf16.h>
#ifndef BM
#define BM 32
#endif
#ifndef STAGES
#define STAGES 3
#endif
__device__ int sfidx(int r,int c,int cols){return ((r/128)*((cols+3)/4)+c/4)*512+(r%32)*16+((r%128)/32)*4+c%4;}
__device__ uint32_t ld32(const uint8_t*p){return *(const uint32_t*)p;}
__device__ void mma4(float*d,uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,uint32_t b0,uint32_t b1,uint32_t sa,uint32_t sb){
 asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};"
 :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"r"(sa),"r"(sb));
}
struct alignas(16) Pipe {uint8_t a[STAGES][BM*32],b[STAGES][64*32],sa[STAGES][BM*4],sb[STAGES][64*4];};
__device__ void stage(Pipe&p,int slot,int kt,const uint8_t*X,const uint8_t*W,const uint8_t*XS,const uint8_t*WS,int row,int col,int M,int N,int K){
 int tid=threadIdx.x;
 for(int i=tid;i<BM*2;i+=128){int r=i/2,off=i%2*16;auto*d=p.a[slot]+r*32+(off^((r&4)*4));
  __pipeline_memcpy_async(d,X+(row+r)*(K/2)+kt*32+off,16,row+r<M?0:16);}
 int rr=tid/2,off=tid%2*16;
 __pipeline_memcpy_async(p.b[slot]+rr*32+(off^((rr&4)*4)),W+(kt*N+col+rr)*32+off,16,col+rr<N?0:16);
 if(tid<BM)__pipeline_memcpy_async(p.sa[slot]+tid*4,XS+sfidx(row+tid,kt*4,K/16),4,row+tid<M?0:4);
 if(tid<64)__pipeline_memcpy_async(p.sb[slot]+tid*4,WS+(kt*N+col+tid)*4,4,col+tid<N?0:4);
 __pipeline_commit();
}

__device__ void store_cross(float v,__nv_bfloat16*out,const float*ag,const float*wg,const __nv_bfloat16*bias,int row,int col,int count,int bn){
 __nv_bfloat16 y=__float2bfloat16_rn(0.f);
 if(row<count){v=__fmul_rn(v,*ag);v=__fmul_rn(v,*wg);v=__bfloat162float(__float2bfloat16_rn(v));if(bias)v=__fadd_rn(v,__bfloat162float(bias[col]));y=__float2bfloat16_rn(v);}
 out[(col/48*bn+row)*48+col%48]=y;
}
template<bool FUSED=false>
__global__ void cross_gemm(const uint8_t*X,const uint8_t*W,const uint8_t*XS,const uint8_t*WS,float*Y,int M,int N,int K,int splits,__nv_bfloat16*out=nullptr,const float*ag=nullptr,const float*wg=nullptr,const __nv_bfloat16*bias=nullptr,int count=0,int bn=0){
 __shared__ Pipe p;int lane=threadIdx.x%32,warp=threadIdx.x/32,g=lane/4,t=lane%4;
 int row=blockIdx.x*BM,col=blockIdx.y*64,begin=blockIdx.z*(K/64/splits),end=begin+K/64/splits;
 float d[BM/16][2][4]={};
 #pragma unroll
 for(int z=0;z<STAGES;z++)stage(p,z,begin+z,X,W,XS,WS,row,col,M,N,K);
 for(int kt=begin;kt<end;kt++){
  if(kt+STAGES<=end)__pipeline_wait_prior(STAGES-1);
  else if constexpr(STAGES==3){if(kt+1<end)__pipeline_wait_prior(1);else __pipeline_wait_prior(0);}
  else __pipeline_wait_prior(0);
  __syncthreads();int s=(kt-begin)%STAGES;
  uint32_t bs[2][2],sf[2];
  #pragma unroll
  for(int j=0;j<2;j++){int nr=warp*8+j*32+g;bs[j][0]=ld32(p.b[s]+nr*32+(t*4^((nr&4)*4)));bs[j][1]=ld32(p.b[s]+nr*32+((t*4+16)^((nr&4)*4)));sf[j]=ld32(p.sb[s]+nr*4);}
  #pragma unroll
  for(int mr=0;mr<BM/16;mr++){
   int r=mr*16+g,lo=t*4^((r&4)*4),hi=(t*4+16)^((r&4)*4);
   uint32_t a0=ld32(p.a[s]+r*32+lo),a1=ld32(p.a[s]+(r+8)*32+lo),a2=ld32(p.a[s]+r*32+hi),a3=ld32(p.a[s]+(r+8)*32+hi),sa=ld32(p.sa[s]+(r+(t%2)*8)*4);
   #pragma unroll
   for(int j=0;j<2;j++)mma4(d[mr][j],a0,a1,a2,a3,bs[j][0],bs[j][1],sa,sf[j]);
  }
  __syncthreads();if(kt+STAGES<end)stage(p,s,kt+STAGES,X,W,XS,WS,row,col,M,N,K);
 }
 Y+=blockIdx.z*M*N;
 #pragma unroll
 for(int mr=0;mr<BM/16;mr++)for(int j=0;j<2;j++){
  int rr=row+mr*16+g,c=col+warp*8+j*32+t*2;
  if constexpr(FUSED){
   if(rr<M){if(c<N)store_cross(d[mr][j][0],out,ag,wg,bias,rr,c,count,bn);if(c+1<N)store_cross(d[mr][j][1],out,ag,wg,bias,rr,c+1,count,bn);}
   if(rr+8<M){if(c<N)store_cross(d[mr][j][2],out,ag,wg,bias,rr+8,c,count,bn);if(c+1<N)store_cross(d[mr][j][3],out,ag,wg,bias,rr+8,c+1,count,bn);}
  }else{  if(rr<M){if(c<N)Y[rr*N+c]=d[mr][j][0];if(c+1<N)Y[rr*N+c+1]=d[mr][j][1];}
  if(rr+8<M){if(c<N)Y[(rr+8)*N+c]=d[mr][j][2];if(c+1<N)Y[(rr+8)*N+c+1]=d[mr][j][3];}
  }
 }
}
__global__ void reduce(const float*p,float*y,int size,int splits){int i=blockIdx.x*256+threadIdx.x;if(i<size){float x=0;for(int s=0;s<splits;s++)x+=p[s*size+i];y[i]=x;}}
extern "C" int fp4_gemm(const uint8_t*x,const uint8_t*w,const uint8_t*xs,const uint8_t*ws,float*p,float*y,int m,int n,int k,int splits,uint64_t stream){
 cross_gemm<false><<<dim3((m+BM-1)/BM,(n+63)/64,splits),128,0,(cudaStream_t)stream>>>(x,w,xs,ws,p,m,n,k,splits);
 if(splits>1)reduce<<<(m*n+255)/256,256,0,(cudaStream_t)stream>>>(p,y,m*n,splits);
 return cudaGetLastError();
}

__global__ void finish_cross(const float*p,__nv_bfloat16*out,const float*ag,const float*wg,const __nv_bfloat16*bias,int m,int n,int splits,int count,int bn){
 int i=blockIdx.x*256+threadIdx.x;if(i>=m*n)return;float v=0;for(int s=0;s<splits;s++)v=__fadd_rn(v,p[s*m*n+i]);store_cross(v,out,ag,wg,bias,i/n,i%n,count,bn);
}

__device__ void cp(uint8_t*d,const uint8_t*s,int n){
   asm volatile("cp.async.cg.shared.global [%0],[%1],16;"::"r"(unsigned(__cvta_generic_to_shared(d))),"l"(s):"memory");
}
// Load one 64-column slice of the shared K axis. W is already packed by K.
template<int BM0,int BN,int MR,int NR,int S>
struct Stack{
 uint8_t a[S][BM0*32],b[S][BN*32],sa[S][BM0*4],sb[S][BN*4];
 __device__ void load(int slot,int kt,const uint8_t*X,const uint8_t*W,const uint8_t*XS,const uint8_t*WS,int row,int col,int N,int K){
  constexpr int T=BM0/MR*(BN/NR)*32;
  int tid=threadIdx.x%T;
  #pragma unroll
  for(int i=tid;i<BM0*2;i+=T){int r=i/2,off=i%2*16;
   __pipeline_memcpy_async(a[slot]+r*32+(off^((r&4)*4)),X+(row+r)*(K/2)+kt*32+off,16);}
  #pragma unroll
  for(int i=tid;i<BN*2;i+=T){int r=i/2,off=i%2*16;
   cp(b[slot]+r*32+(off^((r&4)*4)),W+(kt*N+col+r)*32+off,16);}
  if(tid<BM0)__pipeline_memcpy_async(sa[slot]+tid*4,XS+sfidx(row+tid,kt*4,K/16),4);
  if(tid<BN/4)__pipeline_memcpy_async(sb[slot]+tid*16,WS+(kt*N+col)*4+tid*16,16);
  __pipeline_commit();
 }
};
__device__ void ldm(const void*p,uint32_t*x){
 unsigned a=__cvta_generic_to_shared(p);
 asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(x[0]),"=r"(x[1]),"=r"(x[2]),"=r"(x[3]):"r"(a));
}
template<int R,int C,int MR,int NR,int S,int SP,int K>
__global__ void direct(const uint8_t*X,const uint8_t*W,const uint8_t*XS,const uint8_t*WS,float*Y,int M,int N,__nv_bfloat16*out,const float*ag,const float*wg,const __nv_bfloat16*bias,int count,int bn){
 __shared__ Stack<R,C,MR,NR,S> p;
 constexpr int A=MR/16,B=NR/8,TILES=K/64/SP;
 int lane=threadIdx.x%32,warp=threadIdx.x/32,g=lane/4,t=lane%4;
 int br=warp/(C/NR)*MR,bc=warp%(C/NR)*NR;
 int row=blockIdx.x*R,col=blockIdx.y*C,start=blockIdx.z*TILES;
 float d[A][B][4]={};
 #pragma unroll
 for(int z=0;z<S-1;z++)p.load(z,start+z,X,W,XS,WS,row,col,N,K);
 #pragma unroll 4
 for(int kt=0;kt<TILES;kt++){
  if(kt+S-1<=TILES)__pipeline_wait_prior(S-2);
  else if(kt+2==TILES)__pipeline_wait_prior(1);
  else if(kt+3==TILES)__pipeline_wait_prior(2);
  else __pipeline_wait_prior(0);
  __syncthreads();
  int s=kt%S;
  if(kt+S-1<TILES)p.load((kt+S-1)%S,start+kt+S-1,X,W,XS,WS,row,col,N,K);
  uint32_t b[B/2][4],sf[B];
  #pragma unroll
  for(int j=0;j<B;j+=2){
   int rr=bc+j*8+lane%8+lane/16*8,cc=lane/8%2*16;
   ldm(p.b[s]+rr*32+(cc^((rr&4)*4)),b[j/2]);
   sf[j]=ld32(p.sb[s]+(bc+j*8+g)*4);sf[j+1]=ld32(p.sb[s]+(bc+j*8+8+g)*4);
  }
  #pragma unroll
  for(int i=0;i<A;i++){
   int rr=br+i*16+lane%16,cc=lane/16*16;
   uint32_t a[4];ldm(p.a[s]+rr*32+(cc^((rr&4)*4)),a);
   uint32_t sa=ld32(p.sa[s]+(br+i*16+g+(t%2)*8)*4);
   #pragma unroll
   for(int j=0;j<B;j++)
    mma4(d[i][j],a[0],a[1],a[2],a[3],b[j/2][j%2*2],b[j/2][j%2*2+1],sa,sf[j]);
  }
 }
 #pragma unroll
 for(int j=0;j<B;j++){
  int c=col+bc+j*8+t*2;
  #pragma unroll
  for(int i=0;i<A;i++)for(int l=0;l<2;l++){
   int rr=row+br+i*16+g+l*8;
   float x=d[i][j][l*2],y=d[i][j][l*2+1];
   if constexpr(SP==1){
    __nv_bfloat162 v=__floats2bfloat162_rn((x* *ag)* *wg,(y* *ag)* *wg);
    if(bias)v=__hadd2(v,*(const __nv_bfloat162*)(bias+c));
    if(rr>=count)v=__floats2bfloat162_rn(0,0);
    *(__nv_bfloat162*)(out+(c/48*bn+rr)*48+c%48)=v;
   }else *(float2*)(Y+(blockIdx.z*M+rr)*N+c)=make_float2(x,y);
  }
 }
}
template<int R,int C,int MR,int NR,int S,int SP,int K>
__global__ void splitmerge(const uint8_t*X,const uint8_t*W,const uint8_t*XS,const uint8_t*WS,float*Y,int M,int N,__nv_bfloat16*out,const float*ag,const float*wg,const __nv_bfloat16*bias,int count,int bn){
 extern __shared__ __align__(128) unsigned char mem[];
 constexpr int T=R/MR*(C/NR)*32;
 const int group=threadIdx.x/T;
 auto&p=((Stack<R,C,MR,NR,S>*)mem)[group];
 constexpr int A=MR/16,B=NR/8,TILES=K/64/SP;
 int lane=threadIdx.x%32,warp=(threadIdx.x%T)/32,g=lane/4,t=lane%4;
 int br=warp/(C/NR)*MR,bc=warp%(C/NR)*NR;
 int row=blockIdx.x*R,col=blockIdx.y*C,start=group*TILES;
 float d[A][B][4]={};
 #pragma unroll
 for(int z=0;z<S-1;z++)p.load(z,start+z,X,W,XS,WS,row,col,N,K);
 #pragma unroll 4
 for(int kt=0;kt<TILES;kt++){
  if(kt+S-1<=TILES)__pipeline_wait_prior(S-2);
  else if(kt+2==TILES)__pipeline_wait_prior(1);
  else if(kt+3==TILES)__pipeline_wait_prior(2);
  else __pipeline_wait_prior(0);
  asm volatile("bar.sync %0,%1;"::"r"(group+1),"r"(T):"memory");
  int s=kt%S;
  if(kt+S-1<TILES)p.load((kt+S-1)%S,start+kt+S-1,X,W,XS,WS,row,col,N,K);
  uint32_t b[B/2][4],sf[B];
  #pragma unroll
  for(int j=0;j<B;j+=2){
   int rr=bc+j*8+lane%8+lane/16*8,cc=lane/8%2*16;
   ldm(p.b[s]+rr*32+(cc^((rr&4)*4)),b[j/2]);
   sf[j]=ld32(p.sb[s]+(bc+j*8+g)*4);sf[j+1]=ld32(p.sb[s]+(bc+j*8+8+g)*4);
  }
  #pragma unroll
  for(int i=0;i<A;i++){
   int rr=br+i*16+lane%16,cc=lane/16*16;
   uint32_t a[4];ldm(p.a[s]+rr*32+(cc^((rr&4)*4)),a);
   uint32_t sa=ld32(p.sa[s]+(br+i*16+g+(t%2)*8)*4);
   #pragma unroll
   for(int j=0;j<B;j++)
    mma4(d[i][j],a[0],a[1],a[2],a[3],b[j/2][j%2*2],b[j/2][j%2*2+1],sa,sf[j]);
  }
 }

 __syncthreads();
 float *sm=(float*)mem;
 #pragma unroll
 for(int j=0;j<B;j++)for(int i=0;i<A;i++)for(int l=0;l<2;l++){
  int cc=bc+j*8+t*2,rr=br+i*16+g+l*8;
  *(float2*)(sm+(group*R+rr)*C+(cc^((rr&3)*8)))=make_float2(d[i][j][l*2],d[i][j][l*2+1]);
 }
 __syncthreads();
 #pragma unroll
 for(int z=0;z<(R*C+8*T-1)/(8*T);z++){
  int idx=(threadIdx.x+z*4*T)*2;
  if(idx>=R*C)continue;
  int rr=idx/C,cc=idx%C,c=col+cc;
  float a=0,b=0;
  #pragma unroll
  for(int part=0;part<4;part++){
   float2 t=*(const float2*)(sm+(part*R+rr)*C+(cc^((rr&3)*8)));
   a=__fadd_rn(a,t.x);b=__fadd_rn(b,t.y);
  }
  __nv_bfloat162 v=__floats2bfloat162_rn((a* *ag)* *wg,(b* *ag)* *wg);
  if(bias)v=__hadd2(v,*(const __nv_bfloat162*)(bias+c));
  if(rr>=count)v=__floats2bfloat162_rn(0,0);
  *(__nv_bfloat162*)(out+(c/48*bn+rr)*48+c%48)=v;
 }
}
extern "C" int fp4_cross(const uint8_t*x,const uint8_t*w,const uint8_t*xs,const uint8_t*ws,float*p,__nv_bfloat16*out,const float*ag,const float*wg,const __nv_bfloat16*bias,int m,int n,int k,int splits,int count,int bn,uint64_t stream){
 if(splits==1&&k==2048&&m==128){direct<64,128,32,32,4,1,2048><<<dim3(m/64,n/128,1),256,0,(cudaStream_t)stream>>>(x,w,xs,ws,p,m,n,out,ag,wg,bias,count,bn);}
 else if(splits==4&&k==2048&&m==32){
  auto err=cudaFuncSetAttribute(splitmerge<32,96,32,16,3,4,2048>,cudaFuncAttributeMaxDynamicSharedMemorySize,55296);if(err)return err;
  splitmerge<32,96,32,16,3,4,2048><<<dim3(1,n/96),768,55296,(cudaStream_t)stream>>>(x,w,xs,ws,p,m,n,out,ag,wg,bias,count,bn);
 }
 else  if(splits==1)cross_gemm<true><<<dim3((m+BM-1)/BM,(n+63)/64),128,0,(cudaStream_t)stream>>>(x,w,xs,ws,p,m,n,k,1,out,ag,wg,bias,count,bn);
 else{cross_gemm<false><<<dim3((m+BM-1)/BM,(n+63)/64,splits),128,0,(cudaStream_t)stream>>>(x,w,xs,ws,p,m,n,k,splits);finish_cross<<<(m*n+255)/256,256,0,(cudaStream_t)stream>>>(p,out,ag,wg,bias,m,n,splits,count,bn);}
 return cudaGetLastError();
}
