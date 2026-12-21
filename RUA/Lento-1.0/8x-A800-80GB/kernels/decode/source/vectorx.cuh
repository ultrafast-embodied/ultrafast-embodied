#pragma once
namespace packed_x8 {
// Natural K order within the MMA, compact activation operands.
__device__ __forceinline__ int index(int c){
    return (c&~31) + ((c&6)<<2) + ((c&24)>>2) + (c&1);
}
__device__ __forceinline__ int post_index(int t,int c){
    return (((t/1)*24+c/32)*1+t%1)*32+index(c%32);
}
template<int A,bool LINEAR>
__global__ void reorder(const unsigned* src,uint4* dst){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int a=i/4;
    int g=LINEAR?(a/160):((a/(160*A))*A+a%A);
    int j=LINEAR?(a%160):((a/A)%160);
    int s=16*(g*160+j)+i%4;
    int d=4*((g/A*160+j)*A+g%A)+i%4;
    dst[d]=make_uint4(src[s],src[s+4],src[s+8],src[s+12]);
}
}
