#define _GNU_SOURCE
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <pthread.h>

typedef cudaError_t (*LaunchFn)(cudaGraphExec_t, cudaStream_t);
typedef cudaError_t (*SyncFn)(cudaStream_t);
static LaunchFn native_launch;
static SyncFn native_sync;
static pthread_once_t once = PTHREAD_ONCE_INIT;

struct measurement {
    int armed, launches, intervals, pending, failed;
    cudaStream_t stream;
    struct timespec start, end;
};
static _Thread_local struct measurement sample;

static void resolve(void) {
    void *runtime = dlopen("libcudart.so.12", RTLD_LAZY | RTLD_LOCAL);
    if (runtime) {
        native_launch = (LaunchFn)dlsym(runtime, "cudaGraphLaunch");
        native_sync = (SyncFn)dlsym(runtime, "cudaStreamSynchronize");
    }
    if (!native_launch || !native_sync) {
        fputs("APX timing probe could not resolve the CUDA runtime\n", stderr);
        abort();
    }
}

void apx_scope_arm(void) {
    pthread_once(&once, resolve);
    sample = (struct measurement){.armed = 1};
}

double apx_scope_finish(int *launches, int *intervals) {
    sample.armed = 0;
    *launches = sample.launches;
    *intervals = sample.intervals;
    if (sample.failed || sample.pending || sample.launches != 1 || sample.intervals != 1)
        return -1.0;
    return (sample.end.tv_sec - sample.start.tv_sec) * 1000.0
        + (sample.end.tv_nsec - sample.start.tv_nsec) * 1e-6;
}

cudaError_t cudaGraphLaunch(cudaGraphExec_t graph, cudaStream_t stream) {
    pthread_once(&once, resolve);
    if (sample.armed) {
        sample.launches++;
        sample.pending = 1;
        sample.stream = stream;
        clock_gettime(CLOCK_MONOTONIC, &sample.start);
    }
    cudaError_t status = native_launch(graph, stream);
    if (sample.armed && status != cudaSuccess) sample.failed = 1;
    return status;
}

cudaError_t cudaStreamSynchronize(cudaStream_t stream) {
    pthread_once(&once, resolve);
    cudaError_t status = native_sync(stream);
    if (sample.armed && sample.pending && stream == sample.stream) {
        clock_gettime(CLOCK_MONOTONIC, &sample.end);
        sample.intervals++;
        sample.pending = 0;
        if (status != cudaSuccess) sample.failed = 1;
    }
    return status;
}
