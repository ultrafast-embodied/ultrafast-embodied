// SPDX-License-Identifier: Apache-2.0
// Exact reduction order of the pinned 32x64 four-warp text attention.
// Each new warp owns sixteen complete query heads. No cross-warp softmax.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <math_constants.h>
using V=uint4;
using U=unsigned;
using P=__nv_bfloat162;
__device__ inline U pack22(float a,float b){
    P xy=__floats2bfloat162_rn(a,b);
    U bits;memcpy(&bits,&xy,4);return bits;
}
__device__ inline float exp22(float a){
    float v;
    asm("ex2.approx.f32 %0,%1;":"=f"(v):"f"(__fmul_rn(a,1.4426950408889634f)));
    return v;
}
__device__ inline float div22(float a,float b){
    float v;
    asm("div.full.f32 %0,%1,%2;":"=f"(v):"f"(a),"f"(b));
    return v;
}
__device__ __forceinline__ void mma22(float* acc,V a,U k0,U k1){
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3])
        : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(k0),"r"(k1));
}
template<bool T>
__device__ __forceinline__ V ldm22(U addr){
    V v;
    if constexpr(T)
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3},[%4];":
                   "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"r"(addr):"memory");
    else
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":
                   "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"r"(addr):"memory");
    return v;
}
template<int W>
__device__ __forceinline__ void load22(U s,const V* ptr,int tile,bool valid){
    constexpr int T=W*32;
    int t=threadIdx.x;
    if(valid){
        #pragma unroll
        for(int i=0;i<1024/T;i++){
            int row=(t+i*T)/16;
            int ix=tile*64+row;
            U dst=s+16*((t+i*T)^(row%8));
            asm volatile("cp.async.cg.shared.global [%0],[%1],16,%2;"::
                "r"(dst),"l"(ptr+ix*128+t%16),"r"(ix<984?16:0):"memory");
        }
    }
    asm volatile("cp.async.commit_group;":::"memory");
}
template<int W,int Order,int Slots>
__global__ __launch_bounds__(32*W) void text22(const U* __restrict__ q,const V* __restrict__ keys,
                                               const V* __restrict__ values,U* __restrict__ y){
    constexpr int M=W*4, Variant=0;
    constexpr int tiles=(231+M-1)/M;
    int id=blockIdx.x,head=blockIdx.y;
    if constexpr(Order){head=id%8;id/=8;}
    int base=(tiles-id-1)*M;
    int warp=threadIdx.x/32,lane=threadIdx.x%32;
    int token=base+warp*4+lane/16;
    int feat=4*head+(lane/4)%4;
    int off=feat*64+lane%4;
    auto qq=q+min(230,token)*2048+off;
    auto qr=q+min(230,token+2)*2048+off;
    keys+=head*16;values+=head*16;
    extern __shared__ V sm[];
    U s=__cvta_generic_to_shared(sm);
    int kr=(lane%8)+(lane/16)*8;

    load22<W>(s,keys,0,true);
    load22<W>(s+16384,values,0,true);
    if constexpr(Slots>=3)load22<W>(s+32768,keys,1,true);
    if constexpr(Slots==4)load22<W>(s+49152,values,1,true);
    V a[8];
    #pragma unroll
    for(int k=0;k<8;k++)a[k]=make_uint4(qq[k*8],qr[k*8],qq[k*8+4],qr[k*8+4]);
    float maxv[2]={-CUDART_INF_F,-CUDART_INF_F};
    float denom[2]={};
    float out[16][4]={};
    int steps=(753+min(base+M,231)+63)/64;
    #pragma unroll 1
    for(int b=0;b<steps;b++){
        asm volatile("cp.async.wait_group %0;"::"n"(Slots-1):"memory");
        __syncthreads();
        U sk=s+16384*((2*b)%Slots);
        U sv=s+16384*((2*b+1)%Slots);
        U bk=sk+kr*256;
        U bv=sv+(lane%16)*256;
        float dots[8][4]={};
        #pragma unroll
        for(int k=0;k<8;k++){
            #pragma unroll
            for(int i=0;i<4;i++){
                V key=ldm22<false>(bk+i*4096+16*((k*2+lane/8%2)^(lane%8)));
                mma22(dots[i*2],a[k],key.x,key.y);
                mma22(dots[i*2+1],a[k],key.z,key.w);
            }
        }
        __syncthreads();
        if constexpr(Slots==3)load22<W>(sk,values,b+1,b+1<steps);
        else load22<W>(sk,keys,b+Slots/2,b+Slots/2<steps);
        if (b>=11){
            #pragma unroll
            for(int i=0;i<8;i++){
                #pragma unroll
                for(int r=0;r<2;r++){
                    #pragma unroll
                    for(int j=0;j<2;j++){
                        int col=b*64+i*8+(lane%4)*2+j;
                        if(col>753+token+r*2)dots[i][r*2+j]=-CUDART_INF_F;
                    }
                }
            }
        }
        float alpha[2];
        #pragma unroll
        for(int r=0;r<2;r++){
            float prev=maxv[r];
            float peak=prev;
            #pragma unroll
            for(int i=0;i<8;i++){
                #pragma unroll
                for(int j=0;j<2;j++){
                    auto &x=dots[i][r*2+j];
                    int col=b*64+i*8+(lane%4)*2+j;
                    x=__fmul_rn(x,0.08838834764831845f);
                    peak=fmaxf(peak,x);
                }
            }
            peak=fmaxf(peak,__shfl_xor_sync(0xffffffffu,peak,2));
            peak=fmaxf(peak,__shfl_xor_sync(0xffffffffu,peak,1));
            alpha[r]=exp22(prev-peak);maxv[r]=peak;
            #pragma unroll
            for(int i=0;i<8;i++){
                #pragma unroll
                for(int j=0;j<2;j++){
                    auto &x=dots[i][r*2+j];
                    x=exp22(x-peak);
                }
            }
            float sum[4];
            #pragma unroll
            for(int i=0;i<4;i++){
                int idx=(Variant==0?i:i*2), idx2=idx+(Variant==0?4:1);
                float l=dots[idx][r*2]+dots[idx][r*2+1];
                l=__fadd_rn(l,dots[idx2][r*2]);
                l=__fadd_rn(l,dots[idx2][r*2+1]);
                l+=__shfl_xor_sync(0xffffffffu,l,2);
                l+=__shfl_xor_sync(0xffffffffu,l,1);
                sum[i]=l;
            }
            denom[r]=fmaf(denom[r],alpha[r],(sum[0]+sum[2])+(sum[1]+sum[3]));
        }
        V p[4];
        #pragma unroll
        for(int i=0;i<4;i++){
            auto x=dots[i*2];auto z=dots[i*2+1];
            p[i]=make_uint4(pack22(x[0],x[1]),pack22(x[2],x[3]),pack22(z[0],z[1]),pack22(z[2],z[3]));
        }
        asm volatile("cp.async.wait_group %0;"::"n"(Slots-1):"memory");
        __syncthreads();
        #pragma unroll
        for(int i=0;i<8;i++){
            #pragma unroll
            for(int j=0;j<4;j++){out[i*2][j]*=alpha[j/2];out[i*2+1][j]*=alpha[j/2];}
        }
        #pragma unroll
        for(int k=0;k<4;k++){
            #pragma unroll
            for(int i=0;i<8;i++){
                V value=ldm22<true>(bv+k*4096+16*((i*2+lane/16)^(lane%8)));
                mma22(out[i*2],p[k],value.x,value.y);
                mma22(out[i*2+1],p[k],value.z,value.w);
            }
        }
        __syncthreads();
        if constexpr(Slots==3)load22<W>(sv,keys,b+2,b+2<steps);
        else load22<W>(sv,values,b+Slots/2,b+Slots/2<steps);
    }
    #pragma unroll
    for(int r=0;r<2;r++){
        if(token+2*r<231){
            #pragma unroll
            for(int i=0;i<16;i++){
                y[(token+2*r)*2048+off+i*4]=pack22(div22(out[i][r*2],denom[r]),div22(out[i][r*2+1],denom[r]));
            }
        }
    }
}
extern "C" int matt25(const U*q,const V*k,const V*v,U*y,int code,cudaStream_t st){
    #define TRY(ID,W,O,S) case ID:{ auto rc=cudaFuncSetAttribute(text22<W,O,S>,cudaFuncAttributeMaxDynamicSharedMemorySize,S*16384);if(rc)return rc; text22<W,O,S><<<dim3(((231+4*W-1)/(4*W))*(O?8:1),O?1:8),32*W,S*16384,st>>>(q,k,v,y);break;}
    switch(code){
        TRY(0,2,0,2);TRY(1,2,1,2);TRY(2,4,0,2);TRY(3,4,1,2);
        TRY(4,2,0,3);TRY(5,2,1,3);TRY(6,4,0,3);TRY(7,4,1,3);
        TRY(8,2,0,4);TRY(9,2,1,4);TRY(10,4,0,4);TRY(11,4,1,4);
        default:return -1;
    }
    return cudaGetLastError();
}
