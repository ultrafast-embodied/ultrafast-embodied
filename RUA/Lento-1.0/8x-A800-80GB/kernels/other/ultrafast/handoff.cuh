// Copyright 2026 The RUAInfer Authors.
// SPDX-License-Identifier: Apache-2.0
// Single LIBERO approach only. No free-form Python interpreter on device.
#pragma once

__global__ void translate(const int* planner,int* ground,int* ids,const int* rules,
                          const int* mapping, int n,const int* templ){
    const int left=rules[0],right=rules[1],offset=rules[2],room=rules[3];
    ground[0]=28;ground[1]=1;ground[2]=n;ground[3]=151645;ground[4]=151643;
    ground[6]=n;ground[29]=0;ground[30]=0;ground[31]=2;
    int q=planner[5]-left-right;
    const int* t=planner+32;
    if(!planner[7]||q<1||q>room){ground[8]=-201;return;}
    for(int i=0;i<left;i++)if(t[i]!=rules[4+i]){ground[8]=-202;return;}
    for(int i=0;i<right;i++)if(t[left+q+i]!=rules[4+left+i]){ground[8]=-203;return;}
    for(int i=0;i<q;i++){
        int token=t[left+i];
        if(token<0||token>=248320){ground[8]=-204;return;}
        int target=mapping[2*token+(i==0)];
        if(target<0){ground[8]=-205;return;}
        ids[offset+i]=target;
    }
    for(int i=offset+room;i<n;i++)ids[i-room+q]=templ[i];
    // Trailing slots are right padding. Causality protects all valid tokens.
    ground[2]=ground[6]=n-room+q;
}
__global__ void import_rgb(const unsigned char* src,unsigned char* dst){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<512*512*3)dst[i]=src[i];
}
extern "C" int fetch_rgb(unsigned char* src,unsigned char* dst,cudaStream_t st){
    import_rgb<<<3072,256,0,st>>>(src,dst);
    return cudaGetLastError();
}
extern "C" int connect_models(int* planner,int* ground,int* ids,int* rules,int* mapping,
                               int n,int* templ,cudaStream_t st){
    translate<<<1,1,0,st>>>(planner,ground,ids,rules,mapping,n,templ);
    return cudaGetLastError();
}
__device__ int coord(const int* ids,int digits){
    int v=0;
    if(digits<1||digits>4)return -1;
    for(int i=0;i<digits;i++){
        int d=ids[i]-15;if(d<0||d>9)return -1;
        v=v*10+d;
    }
    return v<=1000?v:-1;
}
__device__ bool project_action(const int* s,int* out,const double* frame){
    // Validate <points coords="1 1 X Y"> including the exact closing token.
    const int* ids=s+32;
    const int header[]={27,7706,23897,428,16,220,16,220};
    int n=s[5];
    if(n<12||ids[n-1]!=755)return false;
    for(int i=0;i<8;i++)if(ids[i]!=header[i])return false;
    int split=8;
    while(split<n-1 && ids[split]!=220)split++;
    if(split>=n-1)return false;
    int x=coord(ids+8,split-8),y=coord(ids+split+1,n-split-2);
    if(x<0||y<0)return false;
    x=__double2int_rn(x*.512); y=__double2int_rn(y*.512);
    if(x>=512||y>=512)return false;
    double depth=frame[32+y*512+x];
    if(!isfinite(depth)||depth<=0)return false;
    double u=(x-frame[2])*depth/frame[0],v=(y-frame[3])*depth/frame[1];
    double* xyz=reinterpret_cast<double*>(out+16);
    for(int j=0;j<3;j++){
        const double* row=frame+4+j*4;
        double w=row[0]*u+row[1]*v+row[2]*depth+row[3];
        if(!isfinite(w))return false;
        xyz[j]=w;
        xyz[3+j]=w+frame[16+j];
    }
    out[28]=x;out[29]=y;
    return true;
}
