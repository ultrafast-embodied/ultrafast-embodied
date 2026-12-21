#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
using bf=__nv_bfloat16;
using U64=unsigned long long;
__device__ inline U64 now(){U64 v;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(v));return v;}
#include "fused.cuh"
#include "tp8.cuh"
#include "delta.cuh"
