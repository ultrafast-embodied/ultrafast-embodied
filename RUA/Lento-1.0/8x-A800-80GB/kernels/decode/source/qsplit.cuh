// Three ordered slices of the original K dimension, including the 64
// padding values of the packed representation. No weight order changes.
// A second independent channel group may take the otherwise empty half
// of the MMA or use a paired warp with the same activation stage.
#pragma once
namespace rotating_projection {
template<int B,int D,int KIND,int WA,int CA,int UN,int ORDER,int EARLY,int END,int LAST,int OCC>
__global__ __launch_bounds__(KIND==2?192:96,OCC)
void qkv(const bf* __restrict__ x,const uint4* __restrict__ wt,bf* __restrict__ y){
    constexpr int P=3,K=5120,J=K/32,M=54,Q=M/B,SPAN=32*B,SW=KIND==2?2:1;
    static_assert(M%B==0 && D*B*P*512<=49152 && D<=4);
    __shared__ uint4 stage[P][D*SPAN];
    int t=threadIdx.x,l=t%32,g=l/4,e=l%4;
    int part=t/32%P,team=t/32/P;
    constexpr int JOBS=KIND==0?256:128;
    int job=blockIdx.x;
    if constexpr(ORDER>1)job=(job%ORDER)*(JOBS/ORDER)+job/ORDER;
    int tile=KIND==0?job/2:job;
    int side=KIND==0?job%2:team;
    int col=tile*16+side*8+g;
    uint4* book=stage[part];
    auto issue=[&](int seq){
        uint4* dest=book+(seq%D)*SPAN;
        #pragma unroll
        for(int k=0;k<(B+SW-1)/SW;k++){
            int off=k*SW+team;
            if(off<B){
                int j=part*M+seq*B+off;
                bool valid=seq<Q && j<J;
                const bf* src=x+(valid?g*K+j*32+8*e:0);
                unsigned addr=static_cast<unsigned>(__cvta_generic_to_shared(dest+off*32+g*4+(e^(g%4))));
                if constexpr(CA)
                    asm volatile("cp.async.ca.shared.global [%0],[%1],16,%2;"::"r"(addr),"l"(src),"r"(valid?16:0):"memory");
                else
                    asm volatile("cp.async.cg.shared.global [%0],[%1],16,%2;"::"r"(addr),"l"(src),"r"(valid?16:0):"memory");
            }
        }
        asm volatile("cp.async.commit_group;":::"memory");
    };
    auto sync=[&](){
        if constexpr(SW==2)__syncthreads();
        else __syncwarp();
    };
    float4 r={};
    const uint4* w=wt+(part*M*128+tile)*64+side*32+l;
    #pragma unroll
    for(int q=0;q<D-1;q++)issue(q);
    #pragma unroll UN
    for(int q=0;q<Q;q++){
        if constexpr(EARLY)issue(q+D-1);
        uint4 a[B],b[B];
        #pragma unroll
        for(int j=0;j<B;j++){
            int i=q*B+j;
            if(!END || part*M+i<J){
                a[j]=panels::weights<WA>(w+i*128*64);
                if constexpr(KIND==1)b[j]=panels::weights<WA>(w+i*128*64+32);
                else b[j]={};
            }else{a[j]={};b[j]={};}
        }
        if constexpr(!EARLY)issue(q+D-1);
        asm volatile("cp.async.wait_group %0;"::"n"(D-1):"memory");
        sync();
        #pragma unroll
        for(int j=0;j<B;j++){
            if(END<2 || part*M+q*B+j<J){
                uint4 v=panels::ordered(book+(q%D)*SPAN+32*j,l);
                stripe8::mma8(r,a[j].x,b[j].x,a[j].y,b[j].y,v.x,v.y);
                stripe8::mma8(r,a[j].z,b[j].z,a[j].w,b[j].w,v.z,v.w);
            }
        }
        sync();
    }
    asm volatile("cp.async.wait_group 0;":::"memory");
    __shared__ float4 sums[P*SW][32];
    if(LAST || part)sums[t/32][l]=r;
    __syncthreads();
    if(part)return;
    #pragma unroll
    for(int j=1;j<P;j++){
        float4 v=sums[team*P+j][l];
        r.x+=v.x;r.y+=v.y;
        if constexpr(KIND==1){r.z+=v.z;r.w+=v.w;}
    }
    int off=2*e*2048+col;
    y[off]=__float2bfloat16(r.x);
    y[off+2048]=__float2bfloat16(r.y);
    if constexpr(KIND==1){
        y[off+8]=__float2bfloat16(r.z);
        y[off+2056]=__float2bfloat16(r.w);
    }
}
}
