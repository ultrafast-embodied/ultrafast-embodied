#pragma once
#include "deferred.cuh"
extern "C" int grouped_attention8(const bf* q,const bf* k,const bf* v,const bool* mask,const int64_t* pos,
                       int width,const bf* proj,float2* moments,float* partial,bf* out,cudaStream_t st){
    return full_probability::evaluate<256,2,1,0,0,0,64,2,4,64,2,2,2,1,0,2,256,1,0,0,1,0,1>(q,k,v,mask,pos,width,proj,moments,partial,out,st);
}
