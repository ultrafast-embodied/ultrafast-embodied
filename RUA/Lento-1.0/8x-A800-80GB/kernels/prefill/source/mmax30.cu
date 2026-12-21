// SM80. Lexicographic max of BF16 score and inverted local index.
// The second pass uses the winning tile number to preserve first-index ties.
#include <cuda_runtime.h>
using U=unsigned;
constexpr int VOCAB=151936;
__device__ __forceinline__ U order30(U a){
    U mag=a&0x7fff;
    if(mag>0x7f80)return 65535;
    if(!mag)return 32768;
    return (a&32768)?32768-mag:32768+mag;
}
template<int T>
__device__ __forceinline__ U reduce30(U key){
    __shared__ U partial[T/32];
    U v=__reduce_max_sync(0xffffffffu,key);
    if((threadIdx.x&31)==0)partial[threadIdx.x/32]=v;
    __syncthreads();
    if(threadIdx.x<32)v=__reduce_max_sync(0xffffffffu,threadIdx.x<T/32?partial[threadIdx.x]:0);
    return v;
}
template<int T,int V>
__global__ void localMax30(const uint4* __restrict__ scores,U* out){
    int id=blockIdx.x*T*V+threadIdx.x;
    U key=0;
    #pragma unroll
    for(int j=0;j<V;j++){
        int i=id+j*T;
        if(i<VOCAB/8){
            uint4 z=scores[blockIdx.y*(VOCAB/8)+i];
            #pragma unroll
            for(int k=0;k<8;k++){
                U val=(reinterpret_cast<U*>(&z)[k/2]>>(16*(k%2)))&65535;
                U sub=((j*T+threadIdx.x)*8+k);
                key=max(key,(order30(val)<<16)|(65535-sub));
            }
        }
    }
    key=reduce30<T>(key);
    if(threadIdx.x==0)out[blockIdx.y*gridDim.x+blockIdx.x]=key;
}
template<int T,int V>
__global__ void globalMax30(const U* partial,long long* y){
    constexpr int WIDTH=T*V*8, COUNT=(VOCAB+WIDTH-1)/WIDTH, NT=COUNT<=32?32:COUNT<=64?64:COUNT<=128?128:256;
    const U* p=partial+blockIdx.x*COUNT;
    U key=threadIdx.x<COUNT ? (p[threadIdx.x]&0xffff0000u)|(65535-threadIdx.x):0;
    U best=reduce30<NT>(key);
    if(!threadIdx.x){
        int tile=65535-(best&65535);
        y[blockIdx.x]=tile*WIDTH+65535-(p[tile]&65535);
    }
}
extern "C" int max30(const uint4* input,U* buf,long long*out,int n,int mode,cudaStream_t stream){
    if(n!=1&&n!=2&&n!=8)return cudaErrorInvalidValue;
    #define M(I,T,V) case I:{constexpr int C=(VOCAB+T*V*8-1)/(T*V*8); static_assert(C<=256); localMax30<T,V><<<dim3(C,n),T,0,stream>>>(input,buf);globalMax30<T,V><<<n,(C<=32?32:C<=64?64:C<=128?128:256),0,stream>>>(buf,out);break;}
    switch(mode){
        M(0,128,1);M(1,256,1);M(2,512,1);M(3,1024,1);
        M(4,128,2);M(5,256,2);M(6,512,2);M(7,1024,2);
        default:return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
