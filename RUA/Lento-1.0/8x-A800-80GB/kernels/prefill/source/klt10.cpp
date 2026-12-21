// Find and replay fixed-shape A800 BF16 algorithms with FP32 accumulation.
#include <cublasLt.h>
#include <vector>
#include <stdint.h>
#include <algorithm>
#include <set>
#include <cstring>
#define OK(op) do{ auto s=(op); if(s!=CUBLAS_STATUS_SUCCESS)return -(int)s; }while(0)
struct Plan10 {
    cublasLtHandle_t handle{};
    cublasLtMatrixLayout_t a{},b{},c{};
    cublasLtMatmulDesc_t desc{};
    cublasLtMatmulPreference_t pref{};
    std::vector<cublasLtMatmulHeuristicResult_t> options;
    ~Plan10(){
        if(pref)cublasLtMatmulPreferenceDestroy(pref);
        if(desc)cublasLtMatmulDescDestroy(desc);
        for(auto l:{a,b,c})if(l)cublasLtMatrixLayoutDestroy(l);
        if(handle)cublasLtDestroy(handle);
    }
};
extern "C" int make10(Plan10** result,int m,int n,int k,int workspace,int limit,int seed,int transpose) {
    if(!result || m<=0||n<=0||k<=0||limit<=0||workspace<0)return -100;
    if(n!=2048||k!=4096||transpose)return -111;
    n=1024;
    Plan10*p=new Plan10();
    *result=p;
    OK(cublasLtCreate(&p->handle));
    OK(cublasLtMatmulDescCreate(&p->desc,CUBLAS_COMPUTE_32F,CUDA_R_32F));
    cublasOperation_t trans=transpose?CUBLAS_OP_N:CUBLAS_OP_T;
    OK(cublasLtMatmulDescSetAttribute(p->desc,CUBLASLT_MATMUL_DESC_TRANSA,&trans,sizeof(trans)));
    OK(cublasLtMatrixLayoutCreate(&p->a,CUDA_R_16BF,transpose?n:k,transpose?k:n,transpose?n:k));
    OK(cublasLtMatrixLayoutCreate(&p->b,CUDA_R_16BF,k,m,k));
    OK(cublasLtMatrixLayoutCreate(&p->c,CUDA_R_16BF,n,m,n));
    OK(cublasLtMatmulPreferenceCreate(&p->pref));
    uint64_t bytes=workspace;
    OK(cublasLtMatmulPreferenceSetAttribute(p->pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&bytes,sizeof(bytes)));
    p->options.resize(limit);
    int got=0;
    OK(cublasLtMatmulAlgoGetHeuristic(p->handle,p->desc,p->a,p->b,p->c,p->c,p->pref,limit,p->options.data(),&got));
    p->options.resize(got);
    if(seed<0||seed>=got)return -103;
    auto ref=p->options[seed].algo;
    n=2048;
    OK(cublasLtMatrixLayoutDestroy(p->a));p->a=nullptr;
    OK(cublasLtMatrixLayoutDestroy(p->c));p->c=nullptr;
    OK(cublasLtMatrixLayoutCreate(&p->a,CUDA_R_16BF,k,n,k));
    OK(cublasLtMatrixLayoutCreate(&p->c,CUDA_R_16BF,n,m,n));
    auto get=[&](cublasLtMatmulAlgoCapAttributes_t key){
        size_t sz=0;
        std::vector<int> vals;
        if(cublasLtMatmulAlgoCapGetAttribute(&ref,key,nullptr,0,&sz)!=CUBLAS_STATUS_SUCCESS||!sz)return vals;
        vals.resize(sz/sizeof(int));
        if(cublasLtMatmulAlgoCapGetAttribute(&ref,key,vals.data(),sz,&sz)!=CUBLAS_STATUS_SUCCESS)vals.clear();
        return vals;
    };
    auto tiles=get(CUBLASLT_ALGO_CAP_TILE_IDS),stages=get(CUBLASLT_ALGO_CAP_STAGES_IDS);
    auto sw=get(CUBLASLT_ALGO_CAP_CTA_SWIZZLING_SUPPORT),opt=get(CUBLASLT_ALGO_CAP_CUSTOM_OPTION_MAX);
    int maxsw=sw.empty()?0:std::min(sw.front(),1);
    int maxopt=opt.empty()?0:std::min(opt.front(),2);
    std::set<std::vector<unsigned char>> done;
    p->options.clear();
    auto add=[&](cublasLtMatmulAlgo_t a){
        cublasLtMatmulHeuristicResult_t r{};
        auto rc=cublasLtMatmulAlgoCheck(p->handle,p->desc,p->a,p->b,p->c,p->c,&a,&r);
        if(rc!=CUBLAS_STATUS_SUCCESS || r.state!=CUBLAS_STATUS_SUCCESS || r.workspaceSize>size_t(workspace))return;
        r.algo=a;
        std::vector<unsigned char> id(sizeof(a));
        memcpy(id.data(),&a,sizeof(a));
        if(done.insert(id).second)p->options.push_back(r);
    };
    add(ref);
    for(int option=0;option<=maxopt;option++)
    for(int tile:tiles)for(int stage:stages)for(int swz=0;swz<=maxsw;swz++){
        auto a=ref;
        if(cublasLtMatmulAlgoConfigSetAttribute(&a,CUBLASLT_ALGO_CONFIG_TILE_ID,&tile,4))continue;
        if(cublasLtMatmulAlgoConfigSetAttribute(&a,CUBLASLT_ALGO_CONFIG_STAGES_ID,&stage,4))continue;
        if(cublasLtMatmulAlgoConfigSetAttribute(&a,CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING,&swz,4))continue;
        if(cublasLtMatmulAlgoConfigSetAttribute(&a,CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION,&option,4))continue;
        add(a);
    }
    return p->options.size();
}
extern "C" int describe10(Plan10*p,int i,int* info) {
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
extern "C" int launch10(Plan10*p,int i,const void*x,const void*w,void*y,void*tmp,int sz,cudaStream_t stream) {
    if(!p || i<0||i>=int(p->options.size()))return -101;
    auto&f=p->options[i];
    if(sz<0||f.workspaceSize>size_t(sz))return -102;
    float alpha=1.f,beta=0.f;
    return int(cublasLtMatmul(p->handle,p->desc,&alpha,w,p->a,x,p->b,&beta,y,p->c,
                        y,p->c,&f.algo,tmp,sz,stream));
}
extern "C" void close10(Plan10* p){delete p;}
