#include <cuda_runtime.h>
#include <cuda.h>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <algorithm>
#include <unordered_map>
static thread_local char err[512];
#define CHECK(x) do { auto e=(x); if(e!=cudaSuccess){snprintf(err,sizeof(err),"%s: %s",#x,cudaGetErrorString(e));return -1;} } while(0)
extern "C" const char* error(){return err;}
extern "C" int capture_count(uint64_t stream){cudaStreamCaptureStatus status;unsigned long long id;cudaGraph_t g;auto e=cudaStreamGetCaptureInfo((cudaStream_t)stream,&status,&id,&g,nullptr,nullptr,nullptr);if(e||status!=cudaStreamCaptureStatusActive)return -1;size_t n=0;cudaGraphGetNodes(g,nullptr,&n);return n;}
__global__ void copy_bytes(unsigned char* dst,const unsigned char* src,size_t n){for(size_t i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=blockDim.x*gridDim.x)dst[i]=src[i];}
__global__ void fill_bytes(unsigned char* dst,unsigned value,unsigned elem,size_t width,size_t pitch,size_t height){for(size_t i=blockIdx.x*blockDim.x+threadIdx.x;i<width*elem*height;i+=blockDim.x*gridDim.x){size_t row=i/(width*elem),col=i%(width*elem);dst[row*pitch+col]=(value>>(8*(col%elem)))&255;}}
__global__ void tail(int *step, unsigned long long *handles, int kind) {
  if(threadIdx.x==0 && blockIdx.x==0) {
    int target=kind==0 ? 1 : (*step < 4 ? 1 : 2);
    cudaGraphLaunch((cudaGraphExec_t)handles[target],cudaStreamGraphTailLaunch);
  }
}
extern "C" int append_tail(uint64_t stream,uint64_t step,uint64_t handles,int kind) {
  tail<<<1,1,0,(cudaStream_t)stream>>>((int*)step,(unsigned long long*)handles,kind);
  CHECK(cudaGetLastError()); return 0;
}
extern "C" int instantiate(uint64_t graph,uint64_t stream,uint64_t *out,int *counts) {
 cudaGraph_t g; CHECK(cudaGraphCreate(&g,0)); auto src=(cudaGraph_t)graph;
 size_t n=0; CHECK(cudaGraphGetNodes(src,nullptr,&n)); std::vector<cudaGraphNode_t> nodes(n); CHECK(cudaGraphGetNodes(src,nodes.data(),&n));
 counts[0]=n; counts[1]=0; counts[2]=0; counts[3]=0;
 std::unordered_map<cudaGraphNode_t,cudaGraphNode_t> mapped;size_t ordinary_edges=0,programmatic_edges=0;
 while(mapped.size()<n){bool progress=false;for(auto node:nodes){if(mapped.count(node))continue;
  size_t a=0,b=0;CHECK(cudaGraphNodeGetDependencies(node,nullptr,nullptr,&a));CHECK(cudaGraphNodeGetDependentNodes(node,nullptr,nullptr,&b));std::vector<cudaGraphNode_t> deps(a);std::vector<cudaGraphEdgeData> edge_data(a);CHECK(cudaGraphNodeGetDependencies(node,deps.data(),edge_data.data(),&a));bool ready=true;for(const auto& edge:edge_data){if(edge.type!=cudaGraphDependencyTypeDefault && edge.type!=cudaGraphDependencyTypeProgrammatic){snprintf(err,sizeof(err),"unsupported edge type=%d",int(edge.type));return -1;}}for(auto dep:deps)if(!mapped.count(dep))ready=false;if(!ready)continue;for(const auto& edge:edge_data){if(edge.type==cudaGraphDependencyTypeProgrammatic)programmatic_edges++;else ordinary_edges++;}for(auto &dep:deps)dep=mapped[dep];
  cudaGraphNodeType t;CHECK(cudaGraphNodeGetType(node,&t));cudaKernelNodeParams p{};cudaGraphNode_t outnode;
  if(t==cudaGraphNodeTypeKernel){CUDA_KERNEL_NODE_PARAMS dp{};auto e=cuGraphKernelNodeGetParams((CUgraphNode)node,&dp);if(e){snprintf(err,sizeof(err),"driver get params %d",int(e));return -1;}e=cuGraphAddKernelNode((CUgraphNode*)&outnode,(CUgraph)g,nullptr,0,&dp);if(e){snprintf(err,sizeof(err),"driver add kernel %d",int(e));return -1;}e=cuGraphKernelNodeCopyAttributes((CUgraphNode)outnode,(CUgraphNode)node);if(e){snprintf(err,sizeof(err),"copy kernel attributes %d",int(e));return -1;}}
  else if(t==cudaGraphNodeTypeMemcpy){cudaMemcpy3DParms m{};CHECK(cudaGraphMemcpyNodeGetParams(node,&m));if(m.kind!=cudaMemcpyDeviceToDevice||m.extent.height!=1||m.extent.depth!=1||m.srcArray||m.dstArray){snprintf(err,sizeof(err),"unsupported memcpy");return -1;}auto dst=(char*)m.dstPtr.ptr+m.dstPos.x;auto srcptr=(char*)m.srcPtr.ptr+m.srcPos.x;size_t bytes=m.extent.width;void* args[]={&dst,&srcptr,&bytes};p.func=(void*)copy_bytes;p.gridDim=dim3((bytes+255)/256);p.blockDim=dim3(256);p.kernelParams=args;CHECK(cudaGraphAddKernelNode(&outnode,g,nullptr,0,&p));counts[3]++;}
  else if(t==cudaGraphNodeTypeMemset){cudaMemsetParams m{};CHECK(cudaGraphMemsetNodeGetParams(node,&m));size_t pitch=m.pitch?m.pitch:m.width*m.elementSize;void* args[]={&m.dst,&m.value,&m.elementSize,&m.width,&pitch,&m.height};p.func=(void*)fill_bytes;p.gridDim=dim3((m.width*m.elementSize*m.height+255)/256);p.blockDim=dim3(256);p.kernelParams=args;CHECK(cudaGraphAddKernelNode(&outnode,g,nullptr,0,&p));counts[3]++;}
  else{snprintf(err,sizeof(err),"unsupported node type=%d",(int)t);return -1;}
  if(a){std::vector<cudaGraphNode_t> targets(a,outnode);CHECK(cudaGraphAddDependencies(g,deps.data(),targets.data(),edge_data.data(),a));}
  counts[1]+=a==0;counts[2]+=b==0;mapped[node]=outnode;progress=true;
 }if(!progress){snprintf(err,sizeof(err),"cycle");return -1;}}
 fprintf(stderr,"graph edges default=%zu programmatic=%zu; preserved original dependency types\n",ordinary_edges,programmatic_edges);
 cudaGraphExec_t exec;CHECK(cudaGraphInstantiate(&exec,g,cudaGraphInstantiateFlagDeviceLaunch));CHECK(cudaGraphUpload(exec,(cudaStream_t)stream)); *out=(uint64_t)exec; CHECK(cudaGraphDestroy(g));return 0;
}
extern "C" int launch(uint64_t exec,uint64_t stream){CHECK(cudaGraphLaunch((cudaGraphExec_t)exec,(cudaStream_t)stream));return 0;}
extern "C" int destroy(uint64_t exec){CHECK(cudaGraphExecDestroy((cudaGraphExec_t)exec));return 0;}
