// Find and replay fixed-shape A800 BF16 algorithms with FP32 accumulation.
#include <cublasLt.h>
#include <vector>
#include <stdint.h>
#include <algorithm>
#define OK(op) do{ auto s=(op); if(s!=CUBLAS_STATUS_SUCCESS)return -(int)s; }while(0)
struct Vision10 {
    cublasLtHandle_t handle{};
    cublasLtMatrixLayout_t a{},b{},c{};
    cublasLtMatmulDesc_t desc{};
    cublasLtMatmulPreference_t pref{};
    std::vector<cublasLtMatmulHeuristicResult_t> options;
    ~Vision10(){
        if(pref)cublasLtMatmulPreferenceDestroy(pref);
        if(desc)cublasLtMatmulDescDestroy(desc);
        for(auto l:{a,b,c})if(l)cublasLtMatrixLayoutDestroy(l);
        if(handle)cublasLtDestroy(handle);
    }
};
extern "C" int makeV10(Vision10** result,int m,int n,int k,int workspace,int limit,const void *bias) {
    if(!result || m<=0||n<=0||k<=0||limit<=0||workspace<0)return -100;
    Vision10*p=new Vision10();
    *result=p;
    OK(cublasLtCreate(&p->handle));
    OK(cublasLtMatmulDescCreate(&p->desc,CUBLAS_COMPUTE_32F,CUDA_R_32F));
    cublasOperation_t trans=CUBLAS_OP_T;
    OK(cublasLtMatmulDescSetAttribute(p->desc,CUBLASLT_MATMUL_DESC_TRANSA,&trans,sizeof(trans)));
    if(bias){
        cublasLtEpilogue_t epi=CUBLASLT_EPILOGUE_BIAS;
        OK(cublasLtMatmulDescSetAttribute(p->desc,CUBLASLT_MATMUL_DESC_EPILOGUE,&epi,sizeof(epi)));
        OK(cublasLtMatmulDescSetAttribute(p->desc,CUBLASLT_MATMUL_DESC_BIAS_POINTER,&bias,sizeof(bias)));
    }
    OK(cublasLtMatrixLayoutCreate(&p->a,CUDA_R_16BF,k,n,k));
    OK(cublasLtMatrixLayoutCreate(&p->b,CUDA_R_16BF,k,m,k));
    OK(cublasLtMatrixLayoutCreate(&p->c,CUDA_R_16BF,n,m,n));
    OK(cublasLtMatmulPreferenceCreate(&p->pref));
    uint64_t bytes=workspace;
    OK(cublasLtMatmulPreferenceSetAttribute(p->pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&bytes,sizeof(bytes)));
    p->options.resize(limit);
    int got=0;
    OK(cublasLtMatmulAlgoGetHeuristic(p->handle,p->desc,p->a,p->b,p->c,p->c,p->pref,limit,p->options.data(),&got));
    p->options.resize(got);
    return got;
}
extern "C" int describeV10(Vision10*p,int i,int* info) {
    if(!p || i<0||i>=int(p->options.size()))return -101;
    auto&f=p->options[i];
    info[0]=int(f.workspaceSize);
    size_t size;
    int pos=1;
    for(auto attr:{CUBLASLT_ALGO_CONFIG_ID,CUBLASLT_ALGO_CONFIG_TILE_ID,
             CUBLASLT_ALGO_CONFIG_STAGES_ID,CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
             CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING,
             CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION}){
        OK(cublasLtMatmulAlgoConfigGetAttribute(&f.algo,attr,info+pos,sizeof(int),&size));
        pos++;
    }
    return int(f.state);
}
extern "C" int launchV10(Vision10*p,int i,const void*x,const void*w,void*y,void*tmp,int sz,cudaStream_t stream,const void *bias) {
    if(!p || i<0||i>=int(p->options.size()))return -101;
    auto&f=p->options[i];
    if(sz<0||f.workspaceSize>size_t(sz))return -102;
    if(bias)OK(cublasLtMatmulDescSetAttribute(p->desc,CUBLASLT_MATMUL_DESC_BIAS_POINTER,&bias,sizeof(bias)));
    float alpha=1.f,beta=0.f;
    return int(cublasLtMatmul(p->handle,p->desc,&alpha,w,p->a,x,p->b,&beta,y,p->c,
                        y,p->c,&f.algo,tmp,sz,stream));
}
extern "C" void closeV10(Vision10* p){delete p;}
