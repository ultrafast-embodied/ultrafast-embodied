#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <vector>
#include <cstdio>
#include <cstdint>
#include <algorithm>
using bf = __nv_bfloat16;
using u64 = unsigned long long;
#define TRY(x) do { cudaError_t s_=(x); if(s_!=cudaSuccess){fprintf(stderr,"%s (line %d): %s\n",#x,__LINE__,cudaGetErrorString(s_));return (int)s_;} }while(0)

__device__ __forceinline__ u64 now_ns() {
    u64 t; asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t)); return t;
}
__global__ void marker(u64 *a,int i,const int *step,int stride) {
    if (step) i+=step[0]*stride;
    a[i]=now_ns();
}
extern "C" int mark(cudaStream_t st,u64 *a,int i,const int *step,int stride) {
    marker<<<1,1,0,st>>>(a,i,step,stride);return cudaPeekAtLastError();
}
// OpenCV INTER_AREA upscale, uint8 separable fixed-point resize (11-bit weights).
__device__ __forceinline__ int row(const unsigned char* p,int a) {
    return (p[0]*(2048-a)+p[3]*a)>>4;
}
__global__ void image(const unsigned char *src,const int2 *xy,const bf *lut,bf *dst) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int patch=i/768, c=i/256%3;
    int u=(patch/4%8)*2+patch%2, v=(patch/32%8)*2+(patch/2)%2;
    int2 x=xy[16*u+i%16],y=xy[16*v+i/16%16];
    const auto *p=src+((patch/256*256+y.x)*256+x.x)*3+c;
    int val=(((row(p,x.y)*(2048-y.y))>>16)+((row(p+768,x.y)*y.y)>>16)+2)>>2;
    int j=patch*1536+c*512+i%256;
    dst[j]=dst[j+256]=lut[val];
}
extern "C" int ki(cudaStream_t st,const unsigned char *src,const int2 *xy,const bf *lut,bf *dst){
    image<<<1536,256,0,st>>>(src,xy,lut,dst);return cudaPeekAtLastError();
}
__global__ void state(const float *s,const double *bounds,bf *d){
    int i=threadIdx.x;
    float v=0;
    if(i<8){
        float z=(s[i]-bounds[i])/(bounds[8+i]-bounds[i]);
        v=fminf(1.f,fmaxf(-1.f,2*z-1));
    }
    d[i]=__float2bfloat16(v);
}
extern "C" int ks(cudaStream_t st,const float *s,const double *b,bf *d){
    state<<<1,132,0,st>>>(s,b,d);return cudaPeekAtLastError();
}
__global__ void begin_request(const bf *noise,bf *x,int *step,int64_t *t) {
    int i=blockIdx.x*256+threadIdx.x;
    if (i<5280) x[i]=noise[i];
    if(i==0){*step=0;*t=0;}
}
extern "C" int init_req(cudaStream_t st,const bf *n,bf *x,int *s,int64_t *t){
    begin_request<<<21,256,0,st>>>(n,x,s,t);return cudaPeekAtLastError();
}
__global__ void kick(cudaGraphExec_t *exec){
    if(cudaGraphLaunch(*exec,cudaStreamGraphTailLaunch)!=cudaSuccess) asm("trap;");
}
extern "C" int start_loop(cudaStream_t st,cudaGraphExec_t *exec){
    kick<<<1,1,0,st>>>(exec); return cudaPeekAtLastError();
}
__global__ void save_action(const bf *z,bf *x,const int *step,bf *history,int64_t *t,int64_t *visited){
    int i=blockIdx.x*256+threadIdx.x;
    if(i<5280) {
        x[i]=z[i];
        if(history) history[*step*5280+i]=z[i];
    }
    if(i==0)visited[*step]=*t;
}
__global__ void decode_tail(const bf *x,int *step,int64_t *t,const double *b,double *out,u64 *ts,int single){
    int i=threadIdx.x, k=*step;
    if ((k==3||single) && b && i<112) {
        int d=i%7;
        float a=__bfloat162float(x[i/7*132+d]);
        float r=(fminf(1.f,fmaxf(-1.f,a))+1.f)*0.5f;
        out[i]=__dadd_rn(__dmul_rn((double)r,b[d+7]-b[d]),b[d]);
    }
    __syncthreads();
    if(i==0){
        *step=k+1; *t=250*(k+1);
        if(single||k==3){ts[1]=now_ns();}
        else if(cudaGraphLaunch(cudaGetCurrentGraphExec(),cudaStreamGraphTailLaunch)!=cudaSuccess) asm("trap;");
    }
}
extern "C" int update(cudaStream_t st,const bf *z,bf *x,const int *s,bf *h,int64_t *t,int64_t *v){
    save_action<<<21,256,0,st>>>(z,x,s,h,t,v);return cudaPeekAtLastError();
}
extern "C" int finish(cudaStream_t st,const bf *x,int *s,int64_t *t,const double *b,double *y,u64 *ts,int single){
    decode_tail<<<1,128,0,st>>>(x,s,t,b,y,ts,single);return cudaPeekAtLastError();
}
extern "C" int count(cudaStream_t st){
    cudaGraph_t g;cudaStreamCaptureStatus status;
    if(cudaStreamGetCaptureInfo_v2(st,&status,nullptr,&g,nullptr,nullptr)!=cudaSuccess || status!=cudaStreamCaptureStatusActive)return -1;
    size_t n=0;cudaGraphGetNodes(g,nullptr,&n);return n;
}
extern "C" int inspect(cudaGraph_t g,int *info){
    size_t n=0,roots=0;TRY(cudaGraphGetNodes(g,nullptr,&n));
    TRY(cudaGraphGetRootNodes(g,nullptr,&roots));info[0]=n;info[1]=roots;
    std::vector<cudaGraphNode_t> nodes(n);TRY(cudaGraphGetNodes(g,nodes.data(),&n));
    for(auto node:nodes){
        cudaGraphNodeType ty;TRY(cudaGraphNodeGetType(node,&ty));
        if(ty!=cudaGraphNodeTypeKernel) info[3+std::min(12,int(ty))]++;
        size_t deps=0;TRY(cudaGraphNodeGetDependentNodes(node,nullptr,&deps));if(!deps) info[2]++;
    }
    return 0;
}
extern "C" int instantiate(cudaStream_t st,cudaGraph_t g,cudaGraphExec_t *p){
    TRY(cudaGraphInstantiateWithFlags(p,g,cudaGraphInstantiateFlagDeviceLaunch));
    TRY(cudaGraphUpload(*p,st));return 0;
}
extern "C" int release(cudaGraphExec_t p){TRY(cudaGraphExecDestroy(p));return 0;}
// Replace the allocator's D2D copies and zero-fills with equivalent kernels,
// preserving both sides of each original dependency edge.
__global__ void byte_op(unsigned char *out,const unsigned char *in,size_t bytes,unsigned value) {
    size_t i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<bytes)out[i]=in?in[i]:(value>>(8*(i%4)))&255;
}
extern "C" int kernel_nodes(cudaGraph_t g) {
    size_t n=0;TRY(cudaGraphGetNodes(g,nullptr,&n));
    std::vector<cudaGraphNode_t> list(n);TRY(cudaGraphGetNodes(g,list.data(),&n));
    for(auto node:list) {
        cudaGraphNodeType ty;TRY(cudaGraphNodeGetType(node,&ty));
        if(ty==cudaGraphNodeTypeKernel)continue;
        void *src=nullptr,*dst=nullptr;
        unsigned value=0;size_t bytes=0;
        if(ty==cudaGraphNodeTypeMemset){
            cudaMemsetParams p{};TRY(cudaGraphMemsetNodeGetParams(node,&p));
            if(p.height!=1)return 1001;
            bytes=p.width*p.elementSize;dst=p.dst;
            value=p.value;
            if(p.elementSize==1)value=(value&255u)*0x01010101u;
            if(p.elementSize==2)value=(value&65535u)*0x10001u;
        }else if(ty==cudaGraphNodeTypeMemcpy){
            cudaMemcpy3DParms p{};TRY(cudaGraphMemcpyNodeGetParams(node,&p));
            if(p.extent.height!=1||p.extent.depth!=1||p.srcArray||p.dstArray||p.srcPos.y||p.srcPos.z||p.dstPos.y||p.dstPos.z)return 1002;
            src=(char*)p.srcPtr.ptr+p.srcPos.x;dst=(char*)p.dstPtr.ptr+p.dstPos.x;bytes=p.extent.width;
            for(auto ptr:{src,dst}){
                cudaPointerAttributes attr{};TRY(cudaPointerGetAttributes(&attr,ptr));
                if(attr.type!=cudaMemoryTypeDevice)return 1003;
            }
        }else return 1004;
        size_t a=0,b=0;
        TRY(cudaGraphNodeGetDependencies(node,nullptr,&a));
        TRY(cudaGraphNodeGetDependentNodes(node,nullptr,&b));
        std::vector<cudaGraphNode_t> pred(a),succ(b);
        TRY(cudaGraphNodeGetDependencies(node,pred.data(),&a));
        TRY(cudaGraphNodeGetDependentNodes(node,succ.data(),&b));
        cudaKernelNodeParams par{};
        void *args[]={&dst,&src,&bytes,&value};
        par.func=(void*)byte_op;par.kernelParams=args;
        par.gridDim=dim3((bytes+255)/256);par.blockDim=dim3(256);
        cudaGraphNode_t repl;
        TRY(cudaGraphAddKernelNode(&repl,g,pred.data(),a,&par));
        for(auto next:succ)TRY(cudaGraphAddDependencies(g,&repl,&next,1));
        TRY(cudaGraphDestroyNode(node));
    }
    return 0;
}
