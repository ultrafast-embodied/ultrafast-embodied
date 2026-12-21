"""Parallel partial sums for GEMM with narrow output and long reduction."""
import triton
import triton.language as tl
import torch
@triton.jit
def _partial(X,W,P,N:tl.constexpr,K:tl.constexpr,S:tl.constexpr,BM:tl.constexpr,
             BN:tl.constexpr,BK:tl.constexpr,G:tl.constexpr=1):
    id=tl.program_id(0)
    k=(id//(N//BN))%S
    n=id%(N//BN)*BN+tl.arange(0,BN)
    m=id//((N//BN)*S)*BM+tl.arange(0,BM)
    j=k*(K//S)+tl.arange(0,BK)
    a=tl.zeros([BM,BN],tl.float32)
    for _ in range(K//(S*BK)):
        x=tl.load(X+m[:,None]*K+j[None,:],m[:,None]<41,0.)
        if G==1:
            w=tl.load(W+n[:,None]*K+j[None,:])
        else:
            w=tl.load(W+((n//G)*(K*G)+(n%G)*BK)[:,None]+((j//BK)*(BK*G)+j%BK)[None,:])
        a=tl.dot(x,tl.trans(w),a)
        j+=BK
    tl.store(P+k*41*N+m[:,None]*N+n[None,:],a,m[:,None]<41)

@triton.jit
def _sum(P,R,B,SW,Y,N:tl.constexpr,S:tl.constexpr,BK:tl.constexpr):
    j=tl.program_id(0)*BK+tl.arange(0,BK)
    scale=tl.load(SW)*0.25
    r=tl.load(R+j).to(tl.float32)
    b=tl.load(B+j%N).to(tl.float32)
    v=tl.full((BK,),0.,tl.float32)
    for k in tl.static_range(S):
        v+=tl.load(P+k*41*N+j).to(tl.float32)
    tl.store(Y+j,v*scale+(r+b))

def down(x,op,r,S=4,BM=64,BN=64,BK=128,warps=4,stages=3):
    N,K=op.w.shape
    p=torch.empty((S,41,N),device=x.device,dtype=torch.float32)
    y=torch.empty_like(r)
    _partial[(triton.cdiv(41,BM)*N//BN*S,)](x,op.w,p,N,K,S,BM,BN,BK,getattr(op,"G",1),num_stages=stages,num_warps=warps)
    _sum[(41*N//512,)](p,r,op.bias,op.scale,y,N,S,512,num_warps=2)
    return y

@triton.jit
def _project(X,W,P,R,B,SW,N:tl.constexpr,K:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,ADD:tl.constexpr,G:tl.constexpr=1):
    id=tl.program_id(0)
    n=id%(N//BN)*BN+tl.arange(0,BN)
    m=id//(N//BN)*BM+tl.arange(0,BM)
    j=tl.arange(0,BK)
    scale=tl.load(SW)*.25
    bias=tl.load(B+n).to(tl.float32)
    a=tl.zeros([BM,BN],tl.float32)
    for _ in range(K//BK):
        x=tl.load(X+m[:,None]*K+j[None,:],m[:,None]<41,0.)
        if G==1:
            w=tl.load(W+n[:,None]*K+j[None,:])
        else:
            w=tl.load(W+((n//G)*(K*G)+(n%G)*BK)[:,None]+((j//BK)*(BK*G)+j%BK)[None,:])
        a=tl.dot(x,tl.trans(w),a)
        j+=BK
    off=m[:,None]*N+n[None,:]
    val=a*scale+bias[None,:]
    if ADD:
        val=val+tl.load(R+off,m[:,None]<41,0.).to(tl.float32)
    tl.store(P+off,val,m[:,None]<41)

def project(x,op,r,BM=32,BN=32,BK=128,warps=2,stages=3):
    N,K=op.w.shape
    y=torch.empty((41,N),device=x.device,dtype=torch.bfloat16)
    _project[(triton.cdiv(41,BM)*(N//BN),)](x,op.w,y,r,op.bias,op.scale,N,K,BM,BN,BK,r is not None,getattr(op,"G",1),num_stages=stages,num_warps=warps)
    return y

@triton.jit
def _up(X,W,P,B,SW,BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,G:tl.constexpr=1):
    id=tl.program_id(0)
    n=id%(6144//BN)*BN+tl.arange(0,BN)
    m=id//(6144//BN)*BM+tl.arange(0,BM)
    j=tl.arange(0,BK)
    scale=tl.load(SW)*.125
    bias=tl.load(B+n).to(tl.float32)
    a=tl.zeros([BM,BN],tl.float32)
    for _ in range(1536//BK):
        x=tl.load(X+m[:,None]*1536+j[None,:],m[:,None]<41,0.)
        if G==1:
            w=tl.load(W+n[:,None]*1536+j[None,:])
        else:
            w=tl.load(W+((n//G)*(1536*G)+(n%G)*BK)[:,None]+((j//BK)*(BK*G)+j%BK)[None,:])
        a=tl.dot(x,tl.trans(w),a)
        j+=BK
    y=a*scale+bias[None,:]
    z=y*tl.sigmoid(1.5957691216*y*(1.+.044715*y*y))*4.
    tl.store(P+m[:,None]*6144+n[None,:],tl.minimum(448.,z),m[:,None]<41)

def up(x,op,r=None,BM=64,BN=64,BK=128,warps=4,stages=3):
    y=torch.empty((41,6144),device=x.device,dtype=x.dtype)
    _up[(triton.cdiv(41,BM)*(6144//BN),)](x,op.w,y,op.bias,op.scale,BM,BN,BK,getattr(op,"G",1),num_stages=stages,num_warps=warps)
    return y
