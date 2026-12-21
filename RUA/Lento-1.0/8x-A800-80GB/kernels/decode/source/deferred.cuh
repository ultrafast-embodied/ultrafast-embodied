// Pair neighboring K columns and optionally transpose the QK MMA operands for two heads.
#pragma once
namespace qkr {
template<int B>
__device__ __forceinline__ void permute(float (&x)[4],int g){
    #pragma unroll
    for(int i=0;i<4;i++)if(!(i&B)){
        float t=(g&B)?x[i]:x[i+B];
        t=__shfl_xor_sync(0xffffffff,t,B*4);
        if(g&B)x[i]=t;else x[i+B]=t;
    }
}
template<int T,int MODE,int PAD,int READ,int U,int FULL,int EARLY,int RED,int OCC>
__global__ __launch_bounds__(2*T,OCC) void score(const bf* __restrict__ q,const bf* __restrict__ k,
                    const bool* __restrict__ mask,const int64_t* __restrict__ pos,int width,float* __restrict__ scores){
    static_assert(T==128||T==256);
    constexpr int G=T/128;
    int t=threadIdx.x,w=t/32,l=t%32,g=l/4,e=l%4;
    int base=blockIdx.x*T;
    if(base>pos[7])return;
    int anchor=base+w*16;
    // Key rows 0,1,4,5,... in the first MMA half and 2,3,6,7,...
    // in the second. Natural Q rows require only one coordinate swap.
    int xrow=4*(g/2)+(g&1);
    int qr=2*e+(g&1),kc=4*(g/2);
    uint32_t mask0=0,mask1=0;
    auto read_mask=[&]{
        mask0=*reinterpret_cast<const unsigned*>(mask+qr*width+anchor+kc);
        if constexpr(MODE==1 || MODE==3)
            mask1=*reinterpret_cast<const unsigned*>(mask+g*width+anchor+4*e);
        else if constexpr(MODE==2 || MODE==4)
            mask1=__shfl_sync(0xffffffff,mask0,4*(2*e+(g&1))+g/2);
    };
    if constexpr(EARLY)read_mask();
    const uint4* a=reinterpret_cast<const uint4*>(q+g*768)+e;
    const uint4* b=reinterpret_cast<const uint4*>(k+(anchor+xrow)*256)+e;
    float4 sum[3]={};
    #pragma unroll U
    for(int i=0;i<32;i+=4){
        uint4 x,y,u[3];
        auto keys=[&]{
            if constexpr(READ==1){x=__ldcs(b+i);y=__ldcs(b+i+64);}
            else if constexpr(READ==2){x=__ldcg(b+i);y=__ldcg(b+i+64);}
            else{x=b[i];y=b[i+64];}
        };
        if constexpr(!PAD)keys();
        #pragma unroll
        for(int h=0;h<3;h++){
            if constexpr(FULL==1)u[h]=__ldcg(a+i+32*h);
            else if constexpr(FULL==2)u[h]=__ldcs(a+i+32*h);
            else u[h]=a[i+32*h];
        }
        if constexpr(PAD)keys();
        auto native=[&](int head){
            uint4 m=u[head];
            stripe8::mma8(sum[head],x.x,y.x,x.y,y.y,m.x,m.y);
            stripe8::mma8(sum[head],x.z,y.z,x.w,y.w,m.z,m.w);
        };
        if constexpr(MODE==0){
            #pragma unroll
            for(int j=0;j<3;j++)native(j);
        }else{
            // Heads zero and one provide A's two 8-row fragments.
            // K rows now form B, so two MMAs give adjacent key pairs.
            if constexpr(MODE>=3)native(2);
            stripe8::mma8(sum[0],u[0].x,u[1].x,u[0].y,u[1].y,x.x,x.y);
            stripe8::mma8(sum[1],u[0].x,u[1].x,u[0].y,u[1].y,y.x,y.y);
            stripe8::mma8(sum[0],u[0].z,u[1].z,u[0].w,u[1].w,x.z,x.w);
            stripe8::mma8(sum[1],u[0].z,u[1].z,u[0].w,u[1].w,y.z,y.w);
            if constexpr(MODE<3)native(2);
        }
    }
    if constexpr(!EARLY)read_mask();
    float loss=-__int_as_float(0x7f800000);
    __shared__ float peaks[G*24][8];
    #pragma unroll
    for(int h=0;h<3;h++){
        bool alt=MODE!=0 && h<2;
        int row=alt?g:qr;
        int col=alt?4*e:kc;
        int r=h*8+row;
        unsigned code=alt?mask1:mask0;
        uchar4 bits=*reinterpret_cast<uchar4*>(&code);
        float4 z;
        if(alt){
            z=h==0?make_float4(sum[0].x,sum[0].y,sum[1].x,sum[1].y)
                  :make_float4(sum[0].z,sum[0].w,sum[1].z,sum[1].w);
        }else{
            float reg[4]={sum[h].x,sum[h].y,sum[h].z,sum[h].w};
            permute<1>(reg,g);
            z=make_float4(reg[0],reg[1],reg[2],reg[3]);
        }
        z=make_float4(bits.x?z.x*.0625f:loss,bits.y?z.y*.0625f:loss,
                      bits.z?z.z*.0625f:loss,bits.w?z.w*.0625f:loss);
        *reinterpret_cast<float4*>(scores+r*width+anchor+col)=z;
        float m=fmaxf(fmaxf(z.x,z.y),fmaxf(z.z,z.w));
        int gap=alt?1:8;
        m=fmaxf(m,__shfl_xor_sync(0xffffffff,m,gap));
        m=fmaxf(m,__shfl_xor_sync(0xffffffff,m,gap*2));
        if(!col)peaks[(w/8)*24+r][w%8]=m;
    }
    __syncthreads();
    if(t<G*48){
        int plane=t/2,offset=(t&1)*4;
        float m=loss;
        #pragma unroll
        for(int j=0;j<4;j++)m=fmaxf(m,peaks[plane][offset+j]);
        int seg=blockIdx.x*(T/64)+(plane/24)*2+(t&1);
        scores[24*width+(plane%24)*(width/64)+seg]=m;
    }
}
}

namespace suffix_attention {
__device__ __forceinline__ float exp2_tile(float a){
    float p;
    asm("ex2.approx.ftz.f32 %0,%1;":"=f"(p):"f"(a));
    return p;
}
// The frozen 64-column FA2 recurrence rescales old accumulators whenever
// a larger maximum is seen in a lower key tile. A parallel suffix max
// gives each tile its running maximum before the BF16 MMA operand round.
// Store the fully rescaled operands in FP32. Denominators use FP32 exp2.
template<int METHOD>
__global__ void normalize(const float* __restrict__ x,const int64_t* __restrict__ pos,int width,float* __restrict__ p){
    constexpr int COUNT=32,T=256,C=64;
    int r=blockIdx.y,g=blockIdx.x,t=threadIdx.x,l=t%32,w=t/32;
    int n=int(pos[7])+1;
    int base=g*COUNT*C;
    float* den=p+24*width+r*32+g;
    if(base>=n){
        if(t==0)*den=0.f;
        return;
    }
    float neg=-__int_as_float(0x7f800000);
    const float* peaks=x+24*width+r*(width/C);
    int m=(n+63)/64;
    float prefix=neg,suffix=neg,own=neg;
    #pragma unroll
    // Four 256-thread stripes cover every 64-column tile at max capacity.
    for(int j=0;j<4;j++){
        int i=t+j*T;
        float v=i<m?peaks[i]:neg;
        if(i<g*32)prefix=fmaxf(prefix,v);
        else if(i>=(g+1)*32)suffix=fmaxf(suffix,v);
        else own=v;
    }
    __shared__ float left[8],right[8],mid[32],running[32],rescale[32],sums[8];
    float local_left=context_norm::reduce32<true,0>(prefix);
    float local_right=context_norm::reduce32<true,0>(suffix);
    if(l==0){left[w]=local_left; right[w]=local_right;}
    if(w==g%8)mid[l]=own;
    __syncthreads();
    constexpr float log2e=1.4426950408889634f;
    if(w==0){
        float hi=context_norm::reduce32<true,0>(l<8?left[l]:neg);
        float tail=context_norm::reduce32<true,0>(l<8?right[l]:neg);
        float v=fmaxf(mid[l],tail);
        #pragma unroll
        for(int j=1;j<32;j*=2)v=fmaxf(v,__shfl_down_sync(0xffffffff,v,j));
        float top=fmaxf(hi,__shfl_sync(0xffffffff,v,0));
        float z=v==neg?0.f:v;
        running[l]=z*log2e;
        rescale[l]=v==neg?0.f:exp2_tile((v-top)*log2e);
    }
    __syncthreads();
    float sum=0.f;
    #pragma unroll
    for(int z=0;z<2;z++){
        int i=base+(z*T+t)*4;
        int tile=z*16+t/16;
        if(i<((n+255)&~255)){
            float4 v=*reinterpret_cast<const float4*>(x+r*width+i);
            float center=running[tile],scale=rescale[tile];
            #pragma unroll
            for(int j=0;j<4;j++){
                float a=reinterpret_cast<float*>(&v)[j];
                float u=exp2_tile(METHOD?__fmul_rn(a,log2e)-center:fmaf(a,log2e,-center));
                sum+=u*scale;
                reinterpret_cast<float*>(&v)[j]=float(__float2bfloat16(u))*scale;
            }
            *reinterpret_cast<float4*>(p+r*width+i)=v;
        }
    }
    float a=context_norm::reduce<256,false,0>(sum,sums);
    if(!t)*den=a;
}
}
namespace full_probability {
template<int C,int S,int U,int Chunk,int Depth,int Early,int LOAD,int STAGE,int PAD>
__global__ __launch_bounds__(32*3*C/(16*S),1) void partition(const float* __restrict__ prob,const bf* __restrict__ v,
                           const int64_t* pos,int width,float* __restrict__ partial){
    constexpr int T=256,H=3,ORDER=0,stride=C,W=C/(16*S);
    constexpr bool INLINE=STAGE==1;
    static_assert(C%64==0 && C%(S*16)==0 && 256%C==0 && H*W<=32);
    static_assert(T%Chunk==0 && Depth>=1 && Depth<=3 && Early<=Chunk/16);
    int base=(ORDER==0?blockIdx.z:blockIdx.x)*T;
    int ch=(ORDER==0?blockIdx.x:blockIdx.z)*C;
    int n=int(pos[7])+1-base;
    if(n<=0)return;
    extern __shared__ __align__(16) unsigned char raw[];
    bf* tile=reinterpret_cast<bf*>(raw);
    int t=threadIdx.x;

    constexpr int Num=T/Chunk;
    __shared__ float denominators[INLINE?24:1];
    static_assert(Num>=Depth && T%Chunk==0 && Chunk%16==0);
    auto copy_stage = [&](int q){
        // Input K rows and the depth-wrapped staging slots are both
        // aligned on 16-key boundaries for the vector permutation.
        int origin=q*Chunk;
        bf* staging=tile+(q%Depth)*Chunk*stride;
        #pragma unroll
        for(int i=t;i<Chunk*C/8;i+=W*H*32){
            int row=i/(C/8),col=i%(C/8)*8;
            int dst=(row&~15)+((row&12)>>1)+((row&2)<<2)+(row&1);
            int where=col^((dst%8)<<3);
            unsigned addr=static_cast<unsigned>(__cvta_generic_to_shared(staging+dst*stride+where));
            int bytes=(origin+row)<n?16:0;
            const bf* src=v+(base+origin+row)*256+ch+col;
            if constexpr(LOAD==0)asm volatile("cp.async.cg.shared.global [%0],[%1],16,%2;"::"r"(addr),"l"(src),"r"(bytes):"memory");
            else if constexpr(LOAD==1)asm volatile("cp.async.ca.shared.global [%0],[%1],16,%2;"::"r"(addr),"l"(src),"r"(bytes):"memory");
            else asm volatile("cp.async.cg.shared.global.L2::128B [%0],[%1],16,%2;"::"r"(addr),"l"(src),"r"(bytes):"memory");
        }
        asm volatile("cp.async.commit_group;":::"memory");
    };
    #pragma unroll
    for(int q=0;q<Depth-1;q++)copy_stage(q);
    int warp=t/32,e=t%4,g=t%32/4;
    int head=blockIdx.y*H+warp/W,sub=warp%W*S*16;
    if constexpr(INLINE){
        #pragma unroll
        for(int row=warp;row<24;row+=W*H){
            float f=prob[24*width+row*32+t%32];
            f=context_norm::reduce32<false,0>(f);
            if(!(t%32))denominators[row]=f;
        }
    }
    const float* p=prob+(head*8+g)*width+base;
    float4 acc[S][3]={};
    #pragma unroll
    for(int q=0;q<Num;q++){
        if constexpr(Depth==1)copy_stage(q);
        float4 ahead[Early?Early:1];
        if(PAD || n-q*Chunk>=Chunk){
            #pragma unroll
            for(int z=0;z<Early;z++)
                ahead[z]=*reinterpret_cast<const float4*>(p+q*Chunk+z*16+e*4);
        }
        // The next copy overwrites only a slot last read BEFORE this barrier.
        // Wait for the oldest of the Depth-1 outstanding groups on each lane.
        if(Depth==3 && q+1<Num)asm volatile("cp.async.wait_group 1;":::"memory");
        else asm volatile("cp.async.wait_group 0;":::"memory");
        __syncthreads();
        if constexpr(Depth>1)if(q+Depth-1<Num)copy_stage(q+Depth-1);
        const bf* s=tile+(q%Depth)*Chunk*stride;
        int k=n-q*Chunk;
        float denom=INLINE?denominators[head*8+g]:1.f;
        if(PAD || k>=Chunk)rows8<Chunk,C,S,U,true,true,true,Early,INLINE>(p+q*Chunk,s,k,head,base,sub,e,acc,ahead,denom);
        else rows8<Chunk,C,S,1,true,false,true,0,INLINE>(p+q*Chunk,s,k,head,base,sub,e,acc,nullptr,denom);
        if constexpr(Depth==1 && Num>1)__syncthreads();
    }
    int parts=width/T;
    #pragma unroll
    for(int b=0;b<S;b++){
        #pragma unroll
        for(int u=0;u<4;u++){
            int col=ch+sub+b*16+g+8*(u/2);
            int r=head*8+2*e+u%2;
            float a=reinterpret_cast<float*>(&acc[b][0])[u];
            float m=reinterpret_cast<float*>(&acc[b][1])[u];
            float l=reinterpret_cast<float*>(&acc[b][2])[u];
            partial[(r*parts+base/T)*256+col]=(a+(m+l))*0x1p-24f;
        }
    }
}
template<int T,int W,int U,int EARLY,bool PREFETCH,int SCALE,int TIMING>
__global__ void merge(const float* __restrict__ partial,const int64_t* pos,
                      const bf* proj,bf* out,int parts,const float* den){
    int t=threadIdx.x,l=t%32,w=t/32;
    int r=blockIdx.y,d=blockIdx.x*32+l;
    int n=int(pos[7])/T+1;
    int head=r/8,row=r%8;
    float denom=1.f;
    if constexpr(TIMING==0 && SCALE!=1)
        if(!w)denom=context_norm::reduce32<false,0>(den[32*r+l]);
    float x=0.f;
    if constexpr(PREFETCH)if(!w)x=float(proj[row*2048+head*512+256+d]);
    float a=0.f;
    if constexpr(EARLY>0){
        #pragma unroll
        for(int i=0;i<EARLY;i++){
            int j=i*W+w;
            if(j<n)a+=partial[(r*parts+j)*256+d];
        }
    }
    #pragma unroll U
    for(int j=EARLY*W+w;j<n;j+=W)a+=partial[(r*parts+j)*256+d];
    __shared__ float v[W][32];
    v[w][l]=a;
    __syncthreads();
    if(w==0){
        if constexpr(TIMING && SCALE!=1)denom=context_norm::reduce32<false,0>(den[32*r+l]);
        float z=0;
        #pragma unroll
        for(int j=0;j<W;j++)z+=v[j][l];
        if constexpr(SCALE==0)z=z/denom;
        if constexpr(SCALE==2)z=context_norm::scale<3>(z,denom);
        if constexpr(SCALE==3)z=z*(1.f/denom);
        if constexpr(!PREFETCH)x=float(proj[row*2048+head*512+256+d]);
        float b=1.f/(1.f+expf(-x));
        out[packed_x8::post_index(row,head*256+d)]=__float2bfloat16(float(__float2bfloat16(z))*b);
    }
}
}

namespace full_probability {
template<int B,int PEAK,int VISIT,int PREFETCH,int SCALE,int TIMING,int C,int S,int U,int Chunk,int Depth,int Early,int LOAD,int PAD,int READ,int QUN,int T,int MODE,int XPAD,int FULL,int PRE,int RED,int OCC>
inline int evaluate(const bf* q,const bf* k,const bf* v,const bool* mask,const int64_t* pos,
                   int width,const bf* proj,float2* tmp,float* prob,bf* out,cudaStream_t st){
    static_assert(T==256 && SCALE==0 && PAD);
    if(width<2048||width>65535||width%256)return cudaErrorInvalidValue;
    constexpr int SM=Chunk*Depth*C*2, NT=32*3*C/(16*S);
    static_assert(NT<=1024 && SM<=163840 && 1024%B==0);
    if(auto rc=cudaFuncSetAttribute(partition<C,S,U,Chunk,Depth,Early,LOAD,(SCALE==1),PAD>,
           cudaFuncAttributeMaxDynamicSharedMemorySize,SM);rc!=cudaSuccess)return rc;
    float* scores=reinterpret_cast<float*>(tmp);
    qkr::score<T,MODE,XPAD,READ,QUN,FULL,PRE,RED,OCC><<<width/T,T*2,0,st>>>(q,k,mask,pos,width,scores);
    if(auto rc=cudaGetLastError();rc!=cudaSuccess)return rc;
    suffix_attention::normalize<0><<<dim3(32,24),256,0,st>>>(scores,pos,width,prob);
    if(auto rc=cudaGetLastError();rc!=cudaSuccess)return rc;
    // The last use of scores is complete. Its storage now holds PV partials.
    partition<C,S,U,Chunk,Depth,Early,LOAD,(SCALE==1),PAD><<<dim3(256/C,1,width/256),NT,SM,st>>>(prob,v,pos,width,scores);
    if(auto rc=cudaGetLastError();rc!=cudaSuccess)return rc;
    merge<256,8,8,8,1,SCALE,TIMING><<<dim3(8,24),256,0,st>>>(scores,pos,proj,out,width/256,prob+24*width);
    return cudaGetLastError();
}
}
