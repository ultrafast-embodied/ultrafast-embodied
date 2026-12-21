// Reversible bit-plane layout for the native BF16 weight words. Every
// fourth bit in the exponent/sign record is interleaved by a full-word
// rotation. A reserved word redirects all eight upper bytes to raw storage.
#pragma once
namespace planes {
constexpr unsigned MASK=0x87878787u, RAW=0xffffffffu;
constexpr int COUNT=272*160*64;
__device__ __forceinline__ unsigned right(unsigned a){return (a>>4)|(a<<28);}
__device__ __forceinline__ unsigned left(unsigned a){return (a<<4)|(a>>28);}
template<int BASE>
__device__ __forceinline__ uint2 reconstruct(unsigned key){
    constexpr unsigned off=0x01010101u*BASE;
    static_assert(BASE>=53 && BASE<=56);
    if constexpr(BASE==56)return make_uint2((key&MASK)|off,(right(key)&MASK)|off);
    return make_uint2((key&MASK)+off,(right(key)&MASK)+off);
}
template<int L>
__device__ __forceinline__ int low_index(int i,int n){
    if constexpr(L==0)return i*2;
    if constexpr(L==1)return (i/64)*192+64+(i%64)*2;
    if constexpr(L==2)return (i/32)*96+(i%32)*2;
    if constexpr(L==3)return (i/64)*128+4*(i%32)+2*(i%64/32);
    return (i/64)*192+4*(i%32)+2*(i%64/32);
}
template<int L>
__device__ __forceinline__ int key_index(int i,int n){
    if constexpr(L==0)return 2*n+i;
    if constexpr(L==1)return (i/64)*192+(i%64);
    if constexpr(L==2)return (i/32)*96+64+(i%32);
    if constexpr(L==3)return 2*n+(i/64)*64+2*(i%32)+(i%64/32);
    return (i/64)*192+128+2*(i%32)+(i%64/32);
}
template<int BASE,int L>
__global__ void arrange(const uint4* __restrict__ src,unsigned* __restrict__ planes,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    constexpr unsigned off=0x01010101u*BASE;
    uint4 z=src[i];
    uint2 lo=make_uint2(__byte_perm(z.x,z.y,0x6420),__byte_perm(z.z,z.w,0x6420));
    uint2 hi=make_uint2(__byte_perm(z.x,z.y,0x7531),__byte_perm(z.z,z.w,0x7531));
    unsigned code=((hi.x-off)&MASK)|left((hi.y-off)&MASK);
    uint2 check=reconstruct<BASE>(code);
    if(check.x!=hi.x || check.y!=hi.y)code=RAW;
    *reinterpret_cast<uint2*>(planes+low_index<L>(i,n))=lo;
    planes[key_index<L>(i,n)]=code;
    if(code==RAW)*reinterpret_cast<uint2*>(planes+3*n+i*2)=hi;
}
template<int W,typename T>
__device__ __forceinline__ T read(const T* p){
    if constexpr(W==1)return __ldcs(p);
    if constexpr(W==2)return __ldcg(p);
    return *p;
}
__device__ __forceinline__ uint4 weave(uint2 lo,uint2 hi){
    return make_uint4(__byte_perm(lo.x,hi.x,0x5140),__byte_perm(lo.x,hi.x,0x7362),
                      __byte_perm(lo.y,hi.y,0x5140),__byte_perm(lo.y,hi.y,0x7362));
}
struct Pair {uint2 lo1,lo2;unsigned k1,k2;};
template<int L,int W,int ORDER>
__device__ __forceinline__ Pair get(const unsigned* wt,int i,int n){
    Pair p;
    auto keys=[&]{
        if constexpr(L>=3){
            uint2 b=read<W>(reinterpret_cast<const uint2*>(wt+key_index<L>(i,n)));
            p.k1=b.x;p.k2=b.y;
        }else{
            p.k1=read<W>(wt+key_index<L>(i,n));
            p.k2=read<W>(wt+key_index<L>(i+32,n));
        }
    };
    if constexpr(ORDER)keys();
    if constexpr(L>=3){
        uint4 all=read<W>(reinterpret_cast<const uint4*>(wt+low_index<L>(i,n)));
        p.lo1=make_uint2(all.x,all.y);p.lo2=make_uint2(all.z,all.w);
    }else{
        p.lo1=read<W>(reinterpret_cast<const uint2*>(wt+low_index<L>(i,n)));
        p.lo2=read<W>(reinterpret_cast<const uint2*>(wt+low_index<L>(i+32,n)));
    }
    if constexpr(!ORDER)keys();
    return p;
}
template<int BASE,int FALL>
__device__ __forceinline__ void expand(Pair p,const unsigned* wt,int i,int n,uint4& a,uint4& b){
    uint2 ha=reconstruct<BASE>(p.k1),hb=reconstruct<BASE>(p.k2);
    const uint2* raw=reinterpret_cast<const uint2*>(wt+3*n)+i;
    if constexpr(FALL==0){
        if(p.k1==RAW)ha=raw[0];
        if(p.k2==RAW)hb=raw[32];
    }else if constexpr(FALL==1){
        if((p.k1==RAW)|(p.k2==RAW)){
            if(p.k1==RAW)ha=raw[0];
            if(p.k2==RAW)hb=raw[32];
        }
    }else{
        if(__any_sync(0xffffffff,(p.k1==RAW)|(p.k2==RAW))){
            if(p.k1==RAW)ha=raw[0];
            if(p.k2==RAW)hb=raw[32];
        }
    }
    a=weave(p.lo1,ha);b=weave(p.lo2,hb);
}
template<int BASE,int L>
__global__ void inverse(const unsigned* wt,uint4* out,int n){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=n/2)return;
    int i=(j/32)*64+j%32;
    Pair p=get<L,0,1>(wt,i,n);
    uint4 a,b;
    expand<BASE,0>(p,wt,i,n,a,b);
    out[i]=a;out[i+32]=b;
}
}
