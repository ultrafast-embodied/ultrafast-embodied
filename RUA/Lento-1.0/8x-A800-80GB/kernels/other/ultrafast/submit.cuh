// Copyright 2026 The RUAInfer Authors.
// SPDX-License-Identifier: Apache-2.0
// Host-only CUDA Runtime calls. One immutable submission per graph layout.
#pragma once

struct Lane {
    cudaStream_t stream;
    cudaGraphExec_t graph;
    cudaEvent_t done;
    void* state;
    void* images;
    const void* staging;
    size_t bytes;
};
static_assert(sizeof(Lane)==7*sizeof(void*));

static cudaError_t enqueue(const Lane* lanes,const void* header,cudaEvent_t uploaded,
                           int consumer,const Lane* side,cudaGraphExec_t continuation){
    #define TRY(call) do{cudaError_t e=(call); if(e!=cudaSuccess)return e;}while(0)
    for(int i=0;i<8;i++){
        const Lane& r=lanes[i];
        TRY(cudaSetDevice(i));
        TRY(cudaMemcpyAsync(r.state,header,128,cudaMemcpyHostToDevice,r.stream));
        if(r.bytes)TRY(cudaMemcpyAsync(r.images,r.staging,r.bytes,cudaMemcpyHostToDevice,r.stream));
        if(i==0 && consumer>=0)TRY(cudaEventRecord(uploaded,r.stream));
        if(i==consumer){
            // The RGB dependency ends at the upload, before the first TP barrier.
            cudaStream_t dst=side?side->stream:r.stream;
            TRY(cudaStreamWaitEvent(dst,uploaded,0));
            if(side)TRY(cudaGraphLaunch(side->graph,dst));
        }
        TRY(cudaGraphLaunch(r.graph,r.stream));
        TRY(cudaEventRecord(r.done,r.stream));
        if(i==consumer && side){
            // Query translation reads committed Planner words only after TP6
            // finishes. Both the frame prefix and the query must be ready.
            TRY(cudaStreamWaitEvent(side->stream,r.done,0));
            TRY(cudaGraphLaunch(continuation,side->stream));
            TRY(cudaEventRecord(side->done,side->stream));
        }
    }
    TRY(cudaSetDevice(0));
    for(int i=1;i<8;i++)TRY(cudaStreamWaitEvent(lanes[0].stream,lanes[i].done,0));
    if(side)TRY(cudaStreamWaitEvent(lanes[0].stream,side->done,0));
    TRY(cudaStreamSynchronize(lanes[0].stream));
    #undef TRY
    return cudaSuccess;
}

extern "C" int submit_tp8(const Lane* lanes,const void* header,cudaEvent_t uploaded,
                          int consumer,const Lane* side,cudaGraphExec_t continuation){
    int previous;
    cudaError_t rc=cudaGetDevice(&previous);
    if(rc!=cudaSuccess)return rc;
    rc=enqueue(lanes,header,uploaded,consumer,side,continuation);
    if(rc!=cudaSuccess){
        // Do not allow pinned storage to be reused after partial submission.
        for(int i=0;i<8;i++){
            cudaSetDevice(i);
            cudaStreamSynchronize(lanes[i].stream);
            if(i==consumer && side)cudaStreamSynchronize(side->stream);
        }
    }
    cudaError_t restore=cudaSetDevice(previous);
    return rc==cudaSuccess?restore:rc;
}
