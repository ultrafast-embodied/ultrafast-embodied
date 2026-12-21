// Normalize 256 components in a warp. Each lane owns four adjacent
// elements in either half and rotates 64 of the 256 channels in pairs.
#pragma once
namespace peer_rope {
struct Work {
    const float *qw,*kw;
    const bf *cos,*sin;
    bf *q,*key,*value;
    const int64_t *pos;
    unsigned *tickets;
};
template<int READ>
__device__ __forceinline__ uint2 load4(const bf* p){
    const auto* a=reinterpret_cast<const uint2*>(p);
    if constexpr(READ==1)return __ldcg(a);
    if constexpr(READ==2)return __ldcs(a);
    return *a;
}
__device__ __forceinline__ float4 f4(uint2 a){
    float2 b=__bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&a.x));
    float2 c=__bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&a.y));
    return make_float4(b.x,b.y,c.x,c.y);
}
__device__ __forceinline__ uint2 b4(float4 v){
    auto a=__floats2bfloat162_rn(v.x,v.y);
    auto b=__floats2bfloat162_rn(v.z,v.w);
    return make_uint2(*reinterpret_cast<unsigned*>(&a),*reinterpret_cast<unsigned*>(&b));
}
__device__ __forceinline__ float4 normalize(float4 a,float inv,float4 w){
    return make_float4(a.x*inv*w.x,a.y*inv*w.y,a.z*inv*w.z,a.w*inv*w.w);
}
template<int ACC,int ROT,bool VALUE,int READ,int EARLY>
__device__ __forceinline__ void row(const bf* proj,Work p,int t,int h,int l){
    const int c=l*4;
    bool key=h==3;
    const bf* x=proj+t*2048+h*512+c;
    const float* w=(key?p.kw:p.qw)+c;
    int slot=key?int(p.pos[t]):t;
    bf* dst=(key?p.key+slot*256:p.q+(t*3+h)*256)+c;
    uint2 a0=load4<READ>(x),a1=load4<READ>(x+128);
    float4 w0=*reinterpret_cast<const float4*>(w);
    float4 w1=*reinterpret_cast<const float4*>(w+128);
    uint2 ca={},sa={};
    if constexpr(EARLY)if(l<16){
        ca=load4<0>(p.cos+t*64+c);
        sa=load4<0>(p.sin+t*64+c);
    }
    if constexpr(VALUE)if(key){
        reinterpret_cast<uint4*>(p.value+slot*256)[l]=*reinterpret_cast<const uint4*>(proj+t*2048+1792+8*l);
    }
    float4 a=f4(a0),b=f4(a1);
    float4 u=make_float4(a.x*a.x,a.y*a.y,a.z*a.z,a.w*a.w);
    float4 v=make_float4(b.x*b.x,b.y*b.y,b.z*b.z,b.w*b.w);
    float s=(u.x+v.x)+(u.y+v.y)+(u.z+v.z)+(u.w+v.w);
    float k=(u.x+u.y+u.z+u.w)+(v.x+v.y+v.z+v.w);
    if(ACC==0?key:(ACC==1))s=k;
    #pragma unroll
    for(int gap=16;gap;gap>>=1){
        if constexpr(ACC==3)s+=__shfl_xor_sync(0xffffffffu,s,gap);
        else s+=__shfl_down_sync(0xffffffffu,s,gap);
    }
    if constexpr(ACC!=3)s=__shfl_sync(0xffffffffu,s,0);
    float inv=rsqrtf(__fmul_rn(s,1.f/256)+1.e-6f);
    a=normalize(a,inv,w0);
    b=normalize(b,inv,w1);
    uint2 z=b4(a);
    *reinterpret_cast<uint2*>(dst+128)=b4(b);
    if constexpr(!EARLY)if(l<16){
        ca=load4<0>(p.cos+t*64+c);
        sa=load4<0>(p.sin+t*64+c);
    }
    if constexpr(ROT==0){
        uint2 partner=make_uint2(__shfl_xor_sync(0xffffffffu,z.x,8),__shfl_xor_sync(0xffffffffu,z.y,8));
        if(l<16){
            #pragma unroll
            for(int i=0;i<2;i++){
                auto* r=reinterpret_cast<__nv_bfloat162*>(&z)+i;
                auto other=reinterpret_cast<__nv_bfloat162*>(&partner)[i];
                auto c=reinterpret_cast<__nv_bfloat162*>(&ca)[i];
                auto sn=reinterpret_cast<__nv_bfloat162*>(&sa)[i];
                *r=l<8?__hfma2(*r,c,__hneg2(__hmul2_rn(other,sn))):__hfma2(other,sn,__hmul2_rn(*r,c));
            }
        }
    }else{
        float4 ac=f4(ca),as=f4(sa),a2=(ROT==2)?a:f4(z);
        #pragma unroll
        for(int i=0;i<4;i++){
            float ai=reinterpret_cast<float*>(&a2)[i];
            float other=__shfl_xor_sync(0xffffffffu,ai,8);
            float tmp=ai*reinterpret_cast<float*>(&ac)[i];
            float off=other*reinterpret_cast<float*>(&as)[i];
            if(l<16)reinterpret_cast<bf*>(&z)[i]=__float2bfloat16(l<8?tmp-off:tmp+off);
        }
    }
    *reinterpret_cast<uint2*>(dst)=z;
}
template<int W,int ORDER,int ACC,int ROT,int READ,int EARLY>
__global__ void simple(const bf* proj,Work p){
    int a=blockIdx.x*W+threadIdx.x/32;
    int h=ORDER==0?a%4:(ORDER==1?a/8:(a/8+1)%4);
    int t=ORDER==0?a/4:a%8;
    row<ACC,ROT,true,READ,EARLY>(proj,p,t,h,threadIdx.x%32);
}
template<int P,int B,int U,int WA,int PRIVATE,int ORDER,int DIST,int SYNC,int ACC,int ROT,int EARLY,int OCC>
__global__ __launch_bounds__(P*32,OCC) void fused(const bf* __restrict__ x,const uint4* __restrict__ wt,bf* proj,Work p){
    static_assert(P==3);
    constexpr int K=5120,N=2048,GATE=0,STEP=0,HALF=2,CACHE=1,ROUND=0,DOUBLE=0,LAYOUT=0,PAD=1,FULL=0,DISTRIBUTE=DIST;
    constexpr int M=(K/32+P-1)/P,J=PAD?P*M:K/32,nt=GATE?N/8:(N+15)/16;
    constexpr int W=HALF==1?P*2:P,slots=DOUBLE?2:1;
    constexpr int stride=32*B;
    static_assert(W*slots*B*512<=49152 && (!GATE||HALF!=2));
    __shared__ uint4 sm[W][slots*stride];
    int t=threadIdx.x,warp=t/32,lane=t%32,e=lane%4,g=lane/4;
    int split=warp%P,half=HALF==0?0:(HALF==1?warp/P:blockIdx.x%2);
    int chunk=blockIdx.x;
    // Interleave all the Q and K heads first. The following V and gate
    // groups can proceed while the last publisher performs the rotation.
    if constexpr(ORDER==1)chunk=((chunk%2)*4+(chunk/2)%4)*32+chunk/8;
    else if constexpr(ORDER==2)chunk=((chunk/128)*4+(chunk%4))*32+((chunk%128)/4);
    else if constexpr(ORDER==3)chunk=((chunk/128)*4+(chunk%128)/32)*32+chunk%32;
    else if constexpr(ORDER==4)chunk=((chunk/128)*4+(chunk/8)%4)*32+((chunk/32)%4)*8+chunk%8;
    if constexpr(ORDER!=0)chunk=((chunk%128)/32)*64+(chunk/128)*32+chunk%32;
    int tile=chunk/2;
    half=chunk%2;
    // A bijection of tile IDs can distribute a group of workers over
    // different memory partitions. Preserve ownership of both halves.
    constexpr int ways=DISTRIBUTE==0?1:DISTRIBUTE;
    static_assert(nt%ways==0);
    if constexpr(ways>1)tile=(tile%ways)*(nt/ways)+tile/ways;
    int col=tile*(GATE?8:16)+g+half*(GATE?N:8);
    float4 y={};
    auto* base=sm[warp];
    if constexpr(DOUBLE)panels::stage<K,P,B,STEP,CACHE>(x,base,0,split,lane);
    constexpr int loop=FULL?((M+B-1)/B):U;
    #pragma unroll loop
    for(int i=0;i<M;i+=B){
        int active=DOUBLE?(i/B)%2:0;
        if constexpr(DOUBLE)panels::stage<K,P,B,STEP,CACHE>(x,base+stride*(1-active),i+B,split,lane);
        else panels::stage<K,P,B,STEP,CACHE>(x,base,i,split,lane);
        uint4 a[B],b[B];
        #pragma unroll
        for(int z=0;z<B;z++){
            int j=STEP?(i+z)*P+split:split*M+i+z;
            bool valid=(i+z<M && j<J);
            int ix=(LAYOUT&1)?(tile*J+j):(j*nt+tile);
            int p=LAYOUT<2?(ix*64+half*32+lane):(LAYOUT==2?((half*J+j)*nt+tile)*32+lane:
                  ((tile*2+half)*J+j)*32+lane);
            constexpr int distance=LAYOUT<2?32:LAYOUT==2?nt*J*32:J*32;
            a[z]=valid?panels::weights<WA>(wt+p):make_uint4(0,0,0,0);
            if constexpr(HALF==0)b[z]=valid?panels::weights<WA>(wt+p+distance):make_uint4(0,0,0,0);
            else b[z]={};
        }
        if constexpr(DOUBLE)asm volatile("cp.async.wait_group 1;":::"memory");
        else asm volatile("cp.async.wait_group 0;":::"memory");
        __syncwarp();
        #pragma unroll
        for(int z=0;z<B;z++){
            uint4 v=panels::ordered(base+stride*active+z*32,lane);
            stripe8::mma8(y,a[z].x,b[z].x,a[z].y,b[z].y,v.x,v.y);
            stripe8::mma8(y,a[z].z,b[z].z,a[z].w,b[z].w,v.z,v.w);
        }
        __syncwarp();
    }
    if constexpr(DOUBLE)asm volatile("cp.async.wait_group 0;":::"memory");
    if constexpr(ROUND){
        y.x=float(__float2bfloat16(y.x));y.y=float(__float2bfloat16(y.y));
        if constexpr(!HALF){y.z=float(__float2bfloat16(y.z));y.w=float(__float2bfloat16(y.w));}
    }
    __shared__ float4 reserved[PRIVATE?W*32:1];
    if constexpr(!PRIVATE)__syncthreads();
    auto* totals=PRIVATE?reserved:reinterpret_cast<float4*>(sm);
    totals[warp*32+lane]=y;
    __syncthreads();
    if(!split){
    #pragma unroll
    for(int j=1;j<P;j++){
        float4 v=totals[(warp+j)*32+lane];
        y.x+=v.x;y.y+=v.y;
        if constexpr(!HALF){y.z+=v.z;y.w+=v.w;}
    }
    // Q, K and gate columns remain in projection memory. V goes straight
    // to the same verification slots as the unfused cache writer.
    if(col<1792){
        proj[2048*(2*e)+col]=__float2bfloat16(y.x);
        proj[2048*(2*e+1)+col]=__float2bfloat16(y.y);
    }else{
        p.value[p.pos[2*e]*256+col-1792]=__float2bfloat16(y.x);
        p.value[p.pos[2*e+1]*256+col-1792]=__float2bfloat16(y.y);
    }
    }
    // Every participating CTA publishes all eight rows with one
    // acquire-release ticket. An atomic increment with limit 31 wraps
    // the counter back to zero at the end of each invocation.
    int h=col/512;
    if((col&256)!=0)return;
    __shared__ unsigned last;
    if constexpr(SYNC==0)__syncthreads();
    else if(!split)__syncwarp();
    if(!t){
        unsigned prev;
        asm volatile("atom.acq_rel.gpu.global.inc.u32 %0,[%1],31;":"=r"(prev):"l"(p.tickets+h):"memory");
        last=prev;
    }
    __syncthreads();
    if(last!=31)return;
    #pragma unroll 1
    for(int tok=warp;tok<8;tok+=P)row<ACC,ROT,false,1,EARLY>(proj,p,tok,h,lane);
}
}
