// One warp owns all 128 FP32 cells of one DeltaNet column. Only the
// distribution of read-only coefficient work varies between schedules.
#pragma once
namespace lagged8 {
__device__ __forceinline__ float tree(float x){
    #pragma unroll
    for(int g=16;g>0;g>>=1)x+=__shfl_xor_sync(0xffffffff,x,g);
    return x;
}
__device__ __forceinline__ float4 unfold(uint2 a){
    float2 x=__bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&a.x));
    float2 y=__bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&a.y));
    return make_float4(x.x,x.y,y.x,y.y);
}
__device__ __forceinline__ float invnorm(uint2 x){
    float4 q=unfold(x);
    float sum=0.f;
    sum+=q.x*q.x;sum+=q.y*q.y;sum+=q.z*q.z;sum+=q.w*q.w;
    return rsqrtf(tree(sum)+1.e-6f);
}
// Reduction order and the normalized dot implementation are compile-time
// decisions. Memory always contains every FP32 recurrent state.
template<int PAIRS>
__device__ __forceinline__ float dot4(float4 x,float4 y){
    float a=0.f,b=0.f;
    #pragma unroll
    for(int j=0;j<4;j++){
        float l=reinterpret_cast<float*>(&x)[j];
        float r=reinterpret_cast<float*>(&y)[j];
        if(PAIRS && (j&1))b+=l*r;
        else a+=l*r;
    }
    return PAIRS?a+b:a;
}
__device__ __forceinline__ float4 mul4(float4 x,float y){
    return make_float4(x.x*y,x.y*y,x.z*y,x.w*y);
}
// Transpose the high shuffle stages into different output rows. Every
// pair remains the original (16,8,4,2,1) FP32 tree, but lanes which used
// to hold duplicate sums now own other queries from the same window.
template<int N,int MODE>
__device__ __forceinline__ float fold(float* x,int l){
    static_assert(N==2 || N==4 || N==8);
    #pragma unroll
    for(int n=N/2;n;n/=2){
        int d=(32/N)*n;
        bool high=(l&d)!=0;
        #pragma unroll
        for(int j=0;j<n;j++){
            float a=x[j],b=x[j+n],keep,send;
            if constexpr(MODE==1){
                unsigned u=__float_as_uint(a),v=__float_as_uint(b);
                unsigned mask=high?~0u:0u;
                unsigned m=(u^v)&mask;
                keep=__uint_as_float(u^m);
                send=__uint_as_float(v^m);
            }else{
                keep=high?b:a;
                send=high?a:b;
            }
            float other=__shfl_xor_sync(0xffffffff,send,d);
            x[j]=MODE==2&&high?__fadd_rn(other,keep):__fadd_rn(keep,other);
        }
    }
    float z=x[0];
    #pragma unroll
    for(int j=16/N;j;j/=2)z+=__shfl_xor_sync(0xffffffff,z,j);
    return z;
}
template<int W,int SHARED,int UNIT,int FACTOR,int PAIRS,int STORE,int READ,int UN,int OCC,int SCATTER,int HANDOFF,int EARLY_NORM,int CG,int WIN,int FENCE,int REVERSE,int READOUT,int N,int ISSUE,int MODE,int PAD,int LOOK>
__global__ __launch_bounds__(32*W,OCC) void eight(const bf* __restrict__ x,const float* __restrict__ decay,
                     const float* __restrict__ beta,float* states,bf* __restrict__ y,const int* control,
                     unsigned* tickets,const bf* __restrict__ weights,const float* __restrict__ gates,bf* __restrict__ packed){
    static_assert(W==8 && !PAIRS && !UNIT && !FACTOR && 8%WIN==0);
    static_assert(WIN%N==0 && SHARED!=0);
    constexpr int D=6*128*128;
    int t=threadIdx.x,w=t/32,l=t%32;
    int h=SCATTER?blockIdx.x%6:blockIdx.y;
    int block=SCATTER?blockIdx.x/6:blockIdx.x;
    int col=block*W+w;
    int slot=control[26];
    int row=w*6+h;
    uint2 scale_vec;
    float4 gate_vec;
    if constexpr(EARLY_NORM&1)scale_vec=reinterpret_cast<const uint2*>(weights)[l];
    if constexpr(EARLY_NORM&2)gate_vec=reinterpret_cast<const float4*>(gates)[row*32+l];
    auto* dst=reinterpret_cast<float4*>(states+(h*128+col)*128)+l;
    const bf* first=x+128*(h/3)+4*l;
    __shared__ float2 shared_inv[SHARED?8:1];
    __shared__ float4 vectors[SHARED==1?16:1][32];
    __shared__ uint2 pairs[SHARED==3?16:1][32];
    __shared__ float output[8][W+PAD];
    __shared__ float aligned_dot[SHARED && FACTOR?8:1];
    float rd=0.f;
    float rb=0.f,rv=0.f;
    if(l<8){
        rd=decay[l*6+h];
        rb=beta[l*6+h];
        rv=float(x[l*1280+512+h*128+col]);
    }
    auto* src=dst+slot*(D/4);
    float4 mem;
    if constexpr(READ==0)mem=*src;
    else if constexpr(READ==1)mem=__ldcs(src);
    else mem=__ldcg(src);
    auto qr=[&](int i){return *reinterpret_cast<const uint2*>(first+i*1280);};
    auto kr=[&](int i){return *reinterpret_cast<const uint2*>(first+i*1280+256);};
    uint2 a[SHARED==0||SHARED==2?8:1],b[SHARED==0||SHARED==2?8:1];
    if constexpr(SHARED==0||SHARED==2){
        #pragma unroll
        for(int j=0;j<8;j++){
            a[j]=qr(j);
            b[j]=kr(j);
        }
    }
    if constexpr(SHARED){
        // A different warp stages each time step. Reuse across the eight
        // output columns covers both normalization and optional q·k.
        uint2 qbits=qr(w),kbits=kr(w);
        float sq=invnorm(qbits),sk=invnorm(kbits);
        if(!l)shared_inv[w]=make_float2(sq,sk);
        float4 q=unfold(qbits),k=unfold(kbits);
        if constexpr(UNIT){q=mul4(q,sq);k=mul4(k,sk);}
        if constexpr(FACTOR){
            float tdot=tree(dot4<PAIRS>(q,k));
            if(!l)aligned_dot[w]=tdot;
        }
        if constexpr(SHARED==1){vectors[2*w][l]=q;vectors[2*w+1][l]=k;}
        if constexpr(SHARED==3){pairs[2*w][l]=qbits;pairs[2*w+1][l]=kbits;}
        __syncthreads();
    }
    // Keep all states in FP32. Within each window the recurrent transition
    // is independent of the query and of its output reduction.
    #pragma unroll UN
    for(int begin=0;begin<8;begin+=WIN){
        float4 states_now[WIN];
        float4 delayed[WIN];
        float partial[WIN];
        #pragma unroll
        for(int j=0;j<WIN;j++){
            int i=begin+j;
            float dr=__shfl_sync(0xffffffff,rd,i);
            float2 gv=make_float2(__shfl_sync(0xffffffff,rb,i),__shfl_sync(0xffffffff,rv,i));
            float4 k;
            float2 inv;
            if constexpr(SHARED)inv=shared_inv[i];
            else inv=make_float2(invnorm(a[i]),invnorm(b[i]));
            if constexpr(SHARED==1)k=vectors[2*i+1][l];
            else if constexpr(SHARED==3)k=unfold(pairs[2*i+1][l]);
            else k=unfold(b[i]);
            if constexpr(READOUT==0){
                if constexpr(SHARED==1)delayed[j]=vectors[2*i][l];
                else if constexpr(SHARED==3)delayed[j]=unfold(pairs[2*i][l]);
                else delayed[j]=unfold(a[i]);
            }
            k=mul4(k,inv.y);
            float4 scaled=mul4(mem,dr);
            float prod=tree(dot4<0>(scaled,k));
            float update=(gv.y-prod)*gv.x;
            #pragma unroll
            for(int b=0;b<4;b++)
                reinterpret_cast<float*>(&mem)[b]=reinterpret_cast<float*>(&scaled)[b]+reinterpret_cast<float*>(&k)[b]*update;
            if constexpr(STORE==1)__stcs(dst+(i+1)*(D/4),mem);
            else if constexpr(STORE==2)__stcg(dst+(i+1)*(D/4),mem);
            else dst[(i+1)*(D/4)]=mem;
            if constexpr(ISSUE){
                float4 v;
                if constexpr(READOUT==0)v=delayed[j];
                else if constexpr(SHARED==1)v=vectors[2*i][l];
                else if constexpr(SHARED==3)v=unfold(pairs[2*i][l]);
                else v=unfold(a[i]);
                partial[j]=dot4<0>(mem,mul4(mul4(v,inv.x),0.08838834764831845f));
            }else states_now[j]=mem;
        }
        if constexpr(FENCE==1)asm volatile("":::"memory");
        if constexpr(FENCE==2)__syncwarp();
        #pragma unroll
        for(int at=0;at<WIN;at+=N){
            int base=REVERSE?WIN-N-at:at;
            float terms[N];
            #pragma unroll
            for(int r=0;r<N;r++){
                int j=base+r,i=begin+j;
                if constexpr(ISSUE)terms[r]=partial[j];
                else{
                    float4 v;
                    if constexpr(READOUT==0)v=delayed[j];
                    else if constexpr(SHARED==1)v=vectors[2*i][l];
                    else if constexpr(SHARED==3)v=unfold(pairs[2*i][l]);
                    else v=unfold(a[i]);
                    terms[r]=dot4<0>(states_now[j],mul4(mul4(v,shared_inv[i].x),0.08838834764831845f));
                }
            }
            int i=begin+base+l/(32/N);
            float ans=fold<N,MODE>(terms,l);
            if(l%(32/N)==0)output[i][w]=ans;
        }
    }
    // Complete one head after its last arriving tile. The preceding projection
    // resets the tickets on every invocation, including every speculative round.
    // There is no spinning or dependence on CTA scheduling order.
    __syncthreads();
    auto put=[&](int pos,int j){
        auto z=__floats2bfloat162_rn(output[pos][2*j],output[pos][2*j+1]);
        reinterpret_cast<__nv_bfloat162*>(y)[(pos*6+h)*64+block*4+j]=z;
    };
    auto arrive=[&](unsigned* addr){
        unsigned old;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0,[%1],1;":"=r"(old):"l"(addr):"memory");
        return old;
    };
    __shared__ unsigned final;
    if constexpr(HANDOFF==0){
        // One warp per verification row for all eight produced columns.
        if(l<4)put(w,l);
        __syncwarp();
        unsigned old=0;
        if(!l)old=arrive(tickets+row);
        unsigned seen=__shfl_sync(0xffffffff,old,0);
        __syncwarp();
        if(seen!=15)return;
    }else{
        if constexpr(HANDOFF==1){
            if(t<32)put(l/4,l%4);
        }else if(l<4)put(w,l);
        __syncthreads();
        if(!t)final=arrive(tickets+h);
        __syncthreads();
        if(final!=15)return;
    }
    // Reload data published by all sixteen column groups after acquire.
    uint2 q;
    uint2* addr=reinterpret_cast<uint2*>(y)+row*32+l;
    if constexpr(CG==1)q=__ldcg(addr);
    else if constexpr(CG==2){
        asm volatile("ld.global.cg.v2.u32 {%0,%1},[%2];":"=r"(q.x),"=r"(q.y):"l"(addr):"memory");
    }else q=*addr;
    if constexpr(!(EARLY_NORM&1))scale_vec=reinterpret_cast<const uint2*>(weights)[l];
    if constexpr(!(EARLY_NORM&2))gate_vec=reinterpret_cast<const float4*>(gates)[row*32+l];
    float4 act=unfold(q);
    float squares[4];
    #pragma unroll
    for(int j=0;j<4;j++){
        float v=reinterpret_cast<float*>(&act)[j];
        squares[j]=v*v;
    }
    float total=squares[0]+squares[1]+squares[2]+squares[3];
    #pragma unroll
    for(int z=16;z;z/=2)total+=__shfl_down_sync(0xffffffff,total,z);
    float factor=rsqrtf(__fmul_rn(__shfl_sync(0xffffffff,total,0),1.f/128)+1.e-6f);
    uint2 ans;
    #pragma unroll
    for(int j=0;j<4;j++){
        float v=reinterpret_cast<float*>(&act)[j]*factor*float(reinterpret_cast<bf*>(&scale_vec)[j]);
        reinterpret_cast<bf*>(&ans)[j]=__float2bfloat16(float(v)*reinterpret_cast<float*>(&gate_vec)[j]);
    }
    reinterpret_cast<unsigned*>(packed)[packed_x8::post_index(w,h*128+4*l)/2]=ans.x;
    reinterpret_cast<unsigned*>(packed)[packed_x8::post_index(w,h*128+4*l+2)/2]=ans.y;
}
}
