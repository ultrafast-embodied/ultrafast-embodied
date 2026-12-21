import torch,triton
import triton.language as tl

from torch import bfloat16 as BF
@triton.jit
def _encode(X,W,T,Step,Y,BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
    i=tl.program_id(0)
    s=tl.load(Step)
    m=i//(1536//BN)*BM+tl.arange(0,BM)
    n=i%(1536//BN)*BN+tl.arange(0,BN)
    t=tl.load(T+s*61440+n)
    k=tl.arange(0,BK)
    a=tl.full([BM,BN],0.,tl.float32)
    for h in range(tl.cdiv(132,BK)):
        x=tl.load(X+m[:,None]*132+k[None,:],(m[:,None]<40)&(k[None,:]<132),0.)
        w=tl.load(W+n[:,None]*132+k[None,:],k[None,:]<132,0.)
        a=tl.dot(x,tl.trans(w),a)
        k+=BK
    v=(a.to(tl.bfloat16)+t[None,:]).to(tl.bfloat16).to(tl.float32)
    tl.store(Y+m[:,None]*1536+n[None,:],v*tl.sigmoid(v),m[:,None]<40)

@triton.jit
def _fc(X,W,B,Y,Pos,State,M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,
        BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,OP:tl.constexpr,BIAS:tl.constexpr):
    i=tl.program_id(0)
    if OP==1:
        if i>=tl.cdiv(M,BM)*tl.cdiv(N,BN):
            j=(i-tl.cdiv(M,BM)*tl.cdiv(N,BN))*128+tl.arange(0,128)
            tl.store(Y+j,tl.load(State+j))
            return
    m=i//tl.cdiv(N,BN)*BM+tl.arange(0,BM)
    n=i%tl.cdiv(N,BN)*BN+tl.arange(0,BN)
    b=tl.load(B+n,n<N,0.)
    k=tl.arange(0,BK)
    a=tl.full([BM,BN],0.,tl.float32)
    for _ in range(K//BK):
        x=tl.load(X+m[:,None]*K+k[None,:],m[:,None]<M,0.)
        w=tl.load(W+n[:,None]*K+k[None,:],n[:,None]<N,0.)
        a=tl.dot(x,tl.trans(w),a)
        k+=BK
    off=m[:,None]*N+n[None,:]
    v=(a+b[None,:].to(tl.float32)).to(tl.bfloat16)
    if not BIAS:v=(a.to(tl.bfloat16)+b[None,:]).to(tl.bfloat16)
    if OP==1:
        p=tl.load(Pos+off,m[:,None]<M,0.)
        v+=p
        off+=1536
    if OP==2:v=tl.maximum(v,0.)
    if OP==3 and BIAS:v=a.to(tl.bfloat16)+b[None,:]
    tl.store(Y+off,v,(m[:,None]<M)&(n[None,:]<N))

@triton.jit
def _euler(X,V,Y):
    i=tl.program_id(0)*128+tl.arange(0,128)
    a=tl.load(X+i,i<5280,0.)
    v=tl.load(V+i,i<5280,0.)
    tl.store(Y+i,a.to(tl.float32)+v.to(tl.float32)*.25,i<5280)
class IO:
    def __init__(self,b):
        self.mode=1
        self.ce=b.ce
        self.tau=b.tau_bias
        self.w=b.wb,b.co
        self.bias=b.h.action_encoder.W3.b[2],b.bo
        self.pos=b.pos
        d=b.h.action_decoder.layer2
        self.d2=d.W[2].T.contiguous()
        self.b2=d.b[2]
        assert torch.equal(b.tau_bias,b.tau_bias[:,:1].expand_as(b.tau_bias))
    def first(self,x,step,cfg):
        m,n,k,w,s=cfg
        y=torch.empty((1,40,1536),device=x.device,dtype=BF)
        _encode[(triton.cdiv(40,m)*1536//n,)](x,self.ce,self.tau,step,y,m,n,k,num_warps=w,num_stages=s)
        return y
    def fc(self,x,op,cfg,st=None):
        m,n,k,w,s=cfg
        a,bi=[(self.w[0],self.bias[0]),(self.w[1],self.bias[1]),(self.d2,self.b2)][op-1]
        d,r=a.shape
        y=torch.empty((1,41 if op==1 else 40,d),device=x.device,dtype=BF)
        grid=triton.cdiv(40,m)*triton.cdiv(d,n)+(12 if op==1 else 0)
        _fc[(grid,)](x,a,bi,y,self.pos,st,40,d,r,m,n,k,op,bool(self.mode & (1<<(op-1))),num_warps=w,num_stages=s)
        return y
