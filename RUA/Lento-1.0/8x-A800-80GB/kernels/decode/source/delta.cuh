// Copyright 2026 The RUAInfer Authors.
// SPDX-License-Identifier: Apache-2.0
// A warp owns a single value column of a 128 by 128 recurrent Gated DeltaNet
// state. Keep its four elements per lane in registers for the whole prompt.
__device__ float sumwarp(float x){
 #pragma unroll
 for(int k=16;k;k>>=1)x+=__shfl_xor_sync(0xffffffff,x,k);
 return x;
}

template<bool Cached>
__global__ void recurrent(const float* inv,const bf* x,const float* decay,const bf* beta,float* state,bf* out,int length,bool prefill,const int* control){
 const int h=blockIdx.y, lane=threadIdx.x, col=blockIdx.x*blockDim.y+threadIdx.y;
 float* mem=state+(h*128+col)*128+4*lane;
 // The head/column strip belongs to one warp. It reads its committed state
 // before overwriting any speculative slot. Slot zero holds the prefill.
 constexpr int stride=6*128*128;
 int slot=control?control[26]:0;
 float4 m=prefill?make_float4(0,0,0,0):*reinterpret_cast<float4*>(mem+slot*stride);
 #pragma unroll 4
 for(int t=0;t<length;t++){
   const bf* p=x+t*1280+(h/3)*128+4*lane;
   float q[4],k[4],normq=0,normk=0,kv=0;
   float decay_t=decay[t*6+h];
   float* a=(float*)&m;
   #pragma unroll
   for(int j=0;j<4;j++){
     a[j]*=decay_t;
     k[j]=__bfloat162float(p[256+j]);
     q[j]=__bfloat162float(p[j]);
     normq+=q[j]*q[j];normk+=k[j]*k[j];
     kv+=a[j]*k[j];
   }
   float kn=Cached?inv[4*t+2+h/3]:rsqrtf(sumwarp(normk)+1.e-6f);
   float qn=Cached?inv[4*t+h/3]:rsqrtf(sumwarp(normq)+1.e-6f);
   float v=__bfloat162float(x[t*1280+512+h*128+col]);
   float d=(v-sumwarp(kv)*kn)*__bfloat162float(beta[t*6+h])*kn;
   float o=0;
   #pragma unroll
   for(int j=0;j<4;j++){a[j]+=k[j]*d;o+=a[j]*q[j];}
   o=sumwarp(o)*qn*0.08838834764831845f;
   if(control)*reinterpret_cast<float4*>(mem+(t+1)*stride)=m;
   if(!lane)out[(t*6+h)*128+col]=__float2bfloat16(o);
 }
 if(!control)*reinterpret_cast<float4*>(mem)=m;
}
extern "C" int scan_delta(float* inv,bf* x,float* decay,bf* beta,float* state,bf* out,int n,int prefill,cudaStream_t st){
 recurrent<true><<<dim3(64,6),dim3(32,2),0,st>>>(inv,x,decay,beta,state,out,n,prefill,nullptr);
 return cudaGetLastError();
}
// One subgroup owns one or more columns, including all eight rollback
// slots. Within each set of four consecutive components use the same
// FP32 dot order. Narrow subgroups first fold the high XOR distances
// locally, then finish the original butterfly across their lanes.
namespace recurrent_rows {
template<int N>
__device__ __forceinline__ float reduce(float (&v)[N]){
    #pragma unroll
    for(int gap=N/2;gap;gap/=2){
        #pragma unroll
        for(int j=0;j<gap;j++)v[j]+=v[j+gap];
    }
    float a=v[0];
    #pragma unroll
    for(int gap=16/N;gap;gap/=2)a+=__shfl_xor_sync(0xffffffff,a,gap,32/N);
    return a;
}
template<int B,int C,int W,int T,bool STREAM,bool STRIPED,int SHARE,int EMIT,int READ>
__global__ __launch_bounds__(W*32,1) void update8(const bf* __restrict__ x,const float* __restrict__ decay,const bf* __restrict__ beta,
                        float* state,bf* __restrict__ out,const int* control){
    static_assert(B*C*W<=128 && (128%(B*C*W))==0 && 8%T==0);
    static_assert(B==1 && C==1 && !STRIPED);
    constexpr int group=32/B;
    constexpr int stride=6*128*128;
    int h=blockIdx.y;
    int tid=blockIdx.x*blockDim.x+threadIdx.x;
    int lane=tid%group,owner=tid/group;
    int start=STRIPED?owner:owner*C;
    constexpr int step=STRIPED?128/C:1;
    // The committed slot may alias a future speculative slot. Read all
    // owned components before overwriting their first private slot.
    int prev=control[26];
    float* base=state+(h*128+start)*128+lane*4;
    __shared__ float2 inv[SHARE?8:1];
    __shared__ uint2 pairs[SHARE==2?16:1][32];
    __shared__ float4 values[SHARE==3?16:1][32];
    __shared__ __align__(16) bf results[EMIT==1?8*W:1];
    __shared__ float fp[EMIT==2?8*W:1];
    float m[C][B][4];
    #pragma unroll
    for(int c=0;c<C;c++){
        #pragma unroll
        for(int j=0;j<B;j++){
            auto ptr=reinterpret_cast<const float4*>(base+c*step*128+prev*stride+j*group*4);
            float4 f;
            if constexpr(READ==0)f=*ptr;
            else if constexpr(READ==1)f=__ldcs(ptr);
            else f=__ldcg(ptr);
            #pragma unroll
            for(int k=0;k<4;k++)m[c][j][k]=reinterpret_cast<float*>(&f)[k];
        }
    }
    // A warp can supply both inverse norms for the entire block.
    // Other schedules also retain the two unmodified BF16 vectors, or
    // their exact FP32 conversions, for reuse by the column owners.
    if constexpr(SHARE){
        #pragma unroll
        for(int i=threadIdx.x/32;i<8;i+=W){
            const bf* ptr=x+i*1280+(h/3)*128+4*lane;
            uint2 q=*reinterpret_cast<const uint2*>(ptr);
            uint2 k=*reinterpret_cast<const uint2*>(ptr+256);
            float2 sums={};
            float4 qf,kf;
            #pragma unroll
            for(int j=0;j<4;j++){
                float a=float(reinterpret_cast<const bf*>(&q)[j]);
                float b=float(reinterpret_cast<const bf*>(&k)[j]);
                reinterpret_cast<float*>(&qf)[j]=a;
                reinterpret_cast<float*>(&kf)[j]=b;
                sums.x+=a*a;sums.y+=b*b;
            }
            if constexpr(SHARE==2){pairs[2*i][lane]=q;pairs[2*i+1][lane]=k;}
            if constexpr(SHARE==3){values[2*i][lane]=qf;values[2*i+1][lane]=kf;}
            #pragma unroll
            for(int k=16;k;k/=2){
                sums.x+=__shfl_xor_sync(0xffffffff,sums.x,k);
                sums.y+=__shfl_xor_sync(0xffffffff,sums.y,k);
            }
            if(!lane)inv[i]=make_float2(rsqrtf(sums.x+1.e-6f),rsqrtf(sums.y+1.e-6f));
        }
        __syncthreads();
    }
    #pragma unroll
    for(int i=0;i<8;i+=T){
        float q[T][B][4],key[T][B][4],qn[T],kn[T];
        float d[T],b[T],value[T][C];
        #pragma unroll
        for(int j=0;j<T;j++){
            int r=i+j;
            const bf* p=x+r*1280+(h/3)*128+4*lane;
            d[j]=decay[r*6+h];
            b[j]=float(beta[r*6+h]);
            #pragma unroll
            for(int c=0;c<C;c++)value[j][c]=float(x[r*1280+512+h*128+start+c*step]);
            float qs[B]={},ks[B]={};
            #pragma unroll
            for(int u=0;u<B;u++){
                if constexpr(SHARE==3){
                    float4 aa=values[2*r][lane],bb=values[2*r+1][lane];
                    #pragma unroll
                    for(int k=0;k<4;k++){
                        q[j][u][k]=reinterpret_cast<float*>(&aa)[k];
                        key[j][u][k]=reinterpret_cast<float*>(&bb)[k];
                    }
                }else{
                    uint2 qa,ka;
                    if constexpr(SHARE==2){
                        qa=pairs[2*r][lane];ka=pairs[2*r+1][lane];
                    }else{
                        qa=*reinterpret_cast<const uint2*>(p);
                        ka=*reinterpret_cast<const uint2*>(p+256);
                    }
                    #pragma unroll
                    for(int k=0;k<4;k++){
                        float a=float(reinterpret_cast<bf*>(&qa)[k]);
                        float l=float(reinterpret_cast<bf*>(&ka)[k]);
                        q[j][u][k]=a;key[j][u][k]=l;
                        if constexpr(!SHARE){qs[u]+=a*a;ks[u]+=l*l;}
                    }
                }
            }
            if constexpr(SHARE){
                float2 v=inv[r];qn[j]=v.x;kn[j]=v.y;
            }else{
                qn[j]=rsqrtf(reduce(qs)+1.e-6f);
                kn[j]=rsqrtf(reduce(ks)+1.e-6f);
            }
        }
        #pragma unroll
        for(int j=0;j<T;j++){
            int r=i+j;
            #pragma unroll
            for(int c=0;c<C;c++){
                float prod[B]={},ans[B]={};
                #pragma unroll
                for(int u=0;u<B;u++){
                    #pragma unroll
                    for(int k=0;k<4;k++){
                        m[c][u][k]*=d[j];
                        prod[u]+=m[c][u][k]*key[j][u][k];
                    }
                }
                float adj=(value[j][c]-reduce(prod)*kn[j])*b[j]*kn[j];
                #pragma unroll
                for(int u=0;u<B;u++){
                    float4 updated;
                    #pragma unroll
                    for(int k=0;k<4;k++){
                        m[c][u][k]+=key[j][u][k]*adj;
                        ans[u]+=m[c][u][k]*q[j][u][k];
                        reinterpret_cast<float*>(&updated)[k]=m[c][u][k];
                    }
                    float4* addr=reinterpret_cast<float4*>(base+c*step*128+(r+1)*stride+u*group*4);
                    if constexpr(STREAM)__stcs(addr,updated);
                    else *addr=updated;
                }
                float y=reduce(ans)*qn[j]*0.08838834764831845f;
                if(!lane){
                    if constexpr(EMIT==1)results[r*W+threadIdx.x/32]=__float2bfloat16(y);
                    else if constexpr(EMIT==2)fp[r*W+threadIdx.x/32]=y;
                    else out[(r*6+h)*128+start+c*step]=__float2bfloat16(y);
                }
            }
        }
    }
    if constexpr(EMIT){
        __syncthreads();
        int u=threadIdx.x;
        if(u<8*(W/2)){
            int t=u/(W/2),p=u%(W/2);
            int col=blockIdx.x*W/2+p;
            __nv_bfloat162 y;
            if constexpr(EMIT==1)y=reinterpret_cast<__nv_bfloat162*>(results)[u];
            else y=__floats2bfloat162_rn(fp[2*u],fp[2*u+1]);
            reinterpret_cast<__nv_bfloat162*>(out)[(6*t+h)*64+col]=y;
        }
    }
}
}

extern "C" int verify_delta(bf*x,float*decay,bf*beta,float*state,bf*out,int*control,cudaStream_t st){
    recurrent_rows::update8<1,1,8,8,1,0,0,2,0><<<dim3(16,6),256,0,st>>>(x,decay,beta,state,out,control);
    return cudaGetLastError();
}

// One thread owns a channel for all eight candidate positions. Read the
// committed window once before overwriting any rollback slot. The packed
// projection is QKV[1280], output gate[768], beta[6], decay[6].
__global__ void prepare_gdn(const bf* x,const float* kernel,const float* A,
 const float* bias,bf* history,const int* s,bf* mixed,float* decay,bf* beta){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 const bf* anchor=history+s[26]*3840+i;
 bf a=anchor[0], b=anchor[1280], c=anchor[2560];
 float4 w=reinterpret_cast<const float4*>(kernel)[i];
 #pragma unroll
 for(int t=0;t<8;t++){
    bf d=x[t*2060+i];
    // Match the separate FP32 products and left-to-right sum before SiLU.
    float v=__fmul_rn(float(a),w.x)+__fmul_rn(float(b),w.y);
    v+=__fmul_rn(float(c),w.z);
    v+=__fmul_rn(float(d),w.w);
    v=float(__float2bfloat16(v));
    mixed[t*1280+i]=__float2bfloat16(v/(1.f+expf(-v)));
    bf* next=history+(t+1)*3840+i;
    next[0]=b;next[1280]=c;next[2560]=d;
    a=b;b=c;c=d;
 }
 if(i<48){
    int h=i%6,offset=(i/6)*2060+2048+h;
    beta[i]=__float2bfloat16(1.f/(1.f+expf(-float(x[offset]))));
    float z=float(x[offset+6])+bias[h];
    decay[i]=expf(A[h]*(z>20.f?z:log1pf(expf(z))));
 }
}
extern "C" int prepare_verify(bf* x,float* kernel,float* A,float* bias,bf* history,
 int* s,bf* mixed,float* decay,bf* beta,cudaStream_t st){
 prepare_gdn<<<20,64,0,st>>>(x,kernel,A,bias,history,s,mixed,decay,beta);
 return cudaGetLastError();
}

template<bool FUSE>
__global__ void gdn_last7(const bf* x,const bf* w,const bf* z,bf* out){
    int lane=threadIdx.x,row=blockIdx.x;
    int i=row*32+lane;
    uint2 q=reinterpret_cast<const uint2*>(x)[i];
    uint2 weights=reinterpret_cast<const uint2*>(w)[lane];
    float a[4],s[4],g[4];
    uint2 gate;
    if constexpr(FUSE){
        float4 v=reinterpret_cast<const float4*>(z)[i];
        #pragma unroll
        for(int j=0;j<4;j++)g[j]=reinterpret_cast<float*>(&v)[j];
    }else gate=reinterpret_cast<const uint2*>(z)[i];
    #pragma unroll
    for(int j=0;j<4;j++){
        a[j]=float(reinterpret_cast<bf*>(&q)[j]);
        s[j]=a[j]*a[j];
        if constexpr(!FUSE){
            float b=float(reinterpret_cast<bf*>(&gate)[j]);
            g[j]=b/(1.f+expf(-b));
        }
    }
    float v=s[0]+s[1]+s[2]+s[3];
    #pragma unroll
    for(int gap=16;gap;gap/=2)v+=__shfl_down_sync(0xffffffff,v,gap);
    float inv=rsqrtf(__fmul_rn(__shfl_sync(0xffffffff,v,0),1.f/128)+1.e-6f);
    uint2 result;
    #pragma unroll
    for(int j=0;j<4;j++){
        bf b=__hmul(__float2bfloat16(a[j]*inv),reinterpret_cast<bf*>(&weights)[j]);
        reinterpret_cast<bf*>(&result)[j]=__float2bfloat16(float(b)*g[j]);
    }
    int col=lane*4;
    reinterpret_cast<unsigned*>(out)[packed_x8::post_index(row/6,(row%6)*128+col)/2]=result.x;
    reinterpret_cast<unsigned*>(out)[packed_x8::post_index(row/6,(row%6)*128+col+2)/2]=result.y;
}

extern "C" int pre_norm7(bf* x,bf* w,bf* z,bf* out,int n,cudaStream_t st){
    gdn_last7<true><<<6*n,32,0,st>>>(x,w,z,out);
    return cudaGetLastError();
}

#include "lagged.cuh"
extern "C" int finalize_delta8(bf*x,float*decay,float*beta,float*state,bf*out,int*control,
                      bf*weights,float*gate,bf*post,cudaStream_t st){
    lagged8::eight<8,3,0,0,0,1,1,1,2,0,2,2,1,8,0,0,1,8,0,0,1,1><<<dim3(16,6),256,0,st>>>(x,decay,beta,state,out,control,
                  reinterpret_cast<unsigned*>(decay+48),weights,gate,post);
    return cudaGetLastError();
}
