#include <cuda_runtime.h>
// Four uint64 values per label: latest start, cumulative duration, count, latest end.
__global__ void block_stamp(unsigned long long* p,int slot,int finish) {
 unsigned long long now; asm volatile("mov.u64 %0, %%globaltimer;":"=l"(now));
 p+=4*slot;
 if(finish){p[1]+=now-p[0];p[2]++;p[3]=now;}else p[0]=now;
}
extern "C" int stamp(unsigned long long* p,int slot,int finish,void* stream) {
 block_stamp<<<1,1,0,(cudaStream_t)stream>>>(p,slot,finish);
 return (int)cudaGetLastError();
}
