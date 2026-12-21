#include <cuda_runtime.h>
#include <stdint.h>
extern "C" int request_io(uint64_t exec,uint64_t stream,void*device_in,const void*host_in,size_t input_bytes,void*host_out,const void*device_out,size_t output_bytes){
 auto s=(cudaStream_t)stream;
 auto e=cudaMemcpyAsync(device_in,host_in,input_bytes,cudaMemcpyHostToDevice,s);if(e)return e;
 e=cudaGraphLaunch((cudaGraphExec_t)exec,s);if(e)return e;
 // KD writes directly into mapped pinned CPU memory; synchronize before reading.
 return cudaStreamSynchronize(s);
}
extern "C" const char*request_error(int code){return cudaGetErrorString((cudaError_t)code);}
