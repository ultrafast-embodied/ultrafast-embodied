// FP32 probabilities are stored in full and never quantized. The only
// BF16 operands below are the three parts of an exact register expansion.
// Multiplying by 2^24 places even FP32 subnormals on or above 2^-125.
// The two residual subtractions are exact (Sterbenz); each successive
// part accounts for a further eight bits. All three products are used.
#pragma once
namespace full_probability {
struct Triple { unsigned x,y,z; };
__device__ __forceinline__ unsigned bits(__nv_bfloat162 v){
    return *reinterpret_cast<const unsigned*>(&v);
}
__device__ __forceinline__ float2 values(unsigned x){
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x));
}
__device__ __forceinline__ Triple expand(float2 p){
    float a=p.x*0x1p24f,b=p.y*0x1p24f;
    unsigned hi=bits(__floats2bfloat162_rn(a,b));
    float2 h=values(hi);
    a-=h.x;b-=h.y;
    unsigned mi=bits(__floats2bfloat162_rn(a,b));
    float2 m=values(mi);
    unsigned lo=bits(__floats2bfloat162_rn(a-m.x,b-m.y));
    return {hi,mi,lo};
}
__device__ __forceinline__ uint4 read_v(const bf* p){
    unsigned addr=static_cast<unsigned>(__cvta_generic_to_shared(p));
    uint4 x;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];":
        "=r"(x.x),"=r"(x.y),"=r"(x.z),"=r"(x.w):"r"(addr));
    return x;
}
__device__ __forceinline__ void product(float4& c,uint4 a,unsigned b0,unsigned b1){
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(c.x),"+f"(c.y),"+f"(c.z),"+f"(c.w)
        : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b0),"r"(b1));
}
template<int T,int C,int S,int U,bool VECTOR,bool FULL,bool SWZ,int PRE,bool INLINE=false>
__device__ __forceinline__ void rows8(const float* p,const bf* smem,int n,int head,int tile,int hbase,int e,
                                      float4 (&acc)[S][3],const float4* staged,float denom=1.f){
    int lane=threadIdx.x%32;
    (void)head;(void)tile;
    constexpr int stride=SWZ?C:C+8;
    int a=(lane%8)+(lane/16)*8;
    int off=a*stride+hbase+((lane/8)%2)*8;
    #pragma unroll U
    for(int i=0;i<T;i+=16){
        float2 l,r;
        if constexpr(FULL){
            if constexpr(VECTOR){
                float4 q;
                if constexpr(PRE>0){
                    if(i<PRE*16)q=staged[i/16];
                    else q=*reinterpret_cast<const float4*>(p+i+4*e);
                }else q=*reinterpret_cast<const float4*>(p+i+4*e);
                l=make_float2(q.x,q.y);r=make_float2(q.z,q.w);
            }else{
                l=*reinterpret_cast<const float2*>(p+i+2*e);
                r=*reinterpret_cast<const float2*>(p+i+2*e+8);
            }
        }else{
            int j=i+e*(VECTOR?4:2),k=j+(VECTOR?2:8);
            l=make_float2(j<n?p[j]:0.f,j+1<n?p[j+1]:0.f);
            r=make_float2(k<n?p[k]:0.f,k+1<n?p[k+1]:0.f);
        }
        if constexpr(INLINE){
            l.x=context_norm::scale<3>(l.x,denom);
            l.y=context_norm::scale<3>(l.y,denom);
            r.x=context_norm::scale<3>(r.x,denom);
            r.y=context_norm::scale<3>(r.y,denom);
        }
        Triple b=expand(l),c=expand(r);
        #pragma unroll
        for(int x=0;x<S;x++){
            constexpr int span=C<64?C:64;
            int col=hbase+((lane/8)%2)*8+16*x;
            int source=SWZ?(a*stride+(col^((a%(span/8))<<3))):off+16*x;
            uint4 v=read_v(smem+i*stride+source);
            product(acc[x][0],v,b.x,c.x);
            product(acc[x][1],v,b.y,c.y);
            product(acc[x][2],v,b.z,c.z);
        }
    }
}
}
