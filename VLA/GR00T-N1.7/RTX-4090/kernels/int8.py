"""Scaled int8 matmul on SM89 with a scale per token and per output."""
import torch
import triton
import triton.language as tl

@triton.jit
def _mm(X,W,A,B,Bias,Res,Y,M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,
        BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,S:tl.constexpr,G:tl.constexpr):
    p=tl.program_id(0)
    if S==0:
        m=(p//(N//BN))*BM+tl.arange(0,BM)
        n=p%(N//BN)*BN+tl.arange(0,BN)
    else:
        m=(p%tl.cdiv(M,BM))*BM+tl.arange(0,BM)
        n=(p//tl.cdiv(M,BM))*BN+tl.arange(0,BN)
    j=tl.arange(0,BK)
    # Mask unfilled rows instead of routing them all to the first row.
    x=X+m[:,None]*K+j[None,:]
    w=W+((n//G)*(K*G)+(n%G)*BK)[:,None]+j[None,:]
    acc=tl.full([BM,BN],0,tl.int32)
    for i in range(K//BK):
        l=tl.load(x,m[:,None]<M,0)
        r=tl.load(w)
        acc=tl.dot(l,tl.trans(r),acc,out_dtype=tl.int32)
        x+=BK
        w+=BK*G
    a=tl.load(A+m,m<M,0.)
    b=tl.load(B+n)
    v=acc.to(tl.float32)*a[:,None]*b[None,:]
    if Bias is not None:
        v+=tl.load(Bias+n).to(tl.float32)[None,:]
    y=v.to(tl.bfloat16)
    if Res is not None:
        y+=tl.load(Res+m[:,None]*N+n[None,:],m[:,None]<M,0.)
    tl.store(Y+m[:,None]*N+n[None,:],y,m[:,None]<M)

class ILinear:
    def __init__(self,w,bias=None):
        a=w.float().contiguous()
        self.scale=a.abs().amax(-1).clamp(min=1e-12)/127.
        self.w=(a/self.scale[:,None]).round().to(torch.int8)
        self.bias=bias
        n,k=self.w.shape
        g={(2048,12288):12288,(6144,2048):64,(8192,2048):128,(2048,24576):256}.get((k,n),128)
        bk=64 if k==2048 and n in (4096,8192) else 128
        self.w=self.w.view(n//g,g,k//bk,bk).transpose(1,2).contiguous().view(n,k)
        self.G=g
    def __call__(self,pair,r=None,cfg=None):
        x,s=pair
        m,k=x.shape
        n=self.w.shape[0]
        y=torch.empty((1,m,n),device=x.device,dtype=torch.bfloat16)
        if hasattr(self,"config"):
            bm,bn,bk,h,g,o,w,t=self.config
            if h==2:
                p=torch.empty((h,m,n),device=x.device,dtype=torch.int32)
                _pieces[(triton.cdiv(m,bm)*(n//bn)*h,)](x,self.w,p,m,n,k,bm,bn,bk,h,g,o,num_warps=w,num_stages=t)
                _fold[(m*n//512,)](p,s,self.scale,r,self.bias,y,m,n,h,512,num_warps=4)
                return y
            cfg=(bm,bn,bk,o,w,t)
        if cfg is None:
            cfg={(2048,24576):(32,256,128,1,4,3),
                 (2048,12288):(32,256,128,1,4,3),
                 (2048,4096):(32,256,64,0,4,5),
                 (2048,6144):(32,256,128,0,4,3),
                 (2048,8192):(32,256,64,0,4,3)}.get((k,n),(32,128,128,0,4,5))
        BM,BN,BK,S,nw,ns=cfg
        _mm[(triton.cdiv(m,BM)*(n//BN),)](x,self.w,s,self.scale,self.bias,r,y,m,n,k,BM,BN,BK,S,self.G,num_warps=nw,num_stages=ns)
        return y
@triton.jit
def _pieces(X,W,Y,M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,H:tl.constexpr,G:tl.constexpr,S:tl.constexpr):
    i=tl.program_id(0)
    if S==0:
        m=i//(N//BN*H)*BM+tl.arange(0,BM)
        h=i//(N//BN)%H
        n=i%(N//BN)*BN+tl.arange(0,BN)
    elif S==1:
        m=i%tl.cdiv(M,BM)*BM+tl.arange(0,BM)
        h=i//tl.cdiv(M,BM)%H
        n=i//(tl.cdiv(M,BM)*H)*BN+tl.arange(0,BN)
    else:
        m=(i//(N//BN))%tl.cdiv(M,BM)*BM+tl.arange(0,BM)
        h=i//((N//BN)*tl.cdiv(M,BM))
        n=i%(N//BN)*BN+tl.arange(0,BN)
    j=h*(K//H)+tl.arange(0,BK)
    off=((n//G)*G*K+(n%G)*BK)[:,None]+((j//BK)*(G*BK)+j%BK)[None,:]
    x=X+m[:,None]*K+j[None,:]
    w=W+off
    a=tl.zeros([BM,BN],tl.int32)
    for i in range(K//(BK*H)):
        l=tl.load(x,m[:,None]<M,0)
        r=tl.load(w)
        a=tl.dot(l,tl.trans(r),a,out_dtype=tl.int32)
        x+=BK
        w+=BK*G
    tl.store(Y+h*M*N+m[:,None]*N+n[None,:],a,m[:,None]<M)
@triton.jit
def _fold(P,A,B,R,Bias,Y,M:tl.constexpr,N:tl.constexpr,H:tl.constexpr,T:tl.constexpr):
    pid=tl.program_id(0)
    id=pid*T+tl.arange(0,T)
    v=tl.full([T],0,tl.int32)
    for j in tl.static_range(H):v+=tl.load(P+j*M*N+id)
    w=tl.load(B+id%N)
    s=tl.load(A+pid//(N//T))
    t=v.to(tl.float32)*s*w
    if Bias is not None:t+=tl.load(Bias+id%N).to(tl.float32)
    a=t.to(tl.bfloat16)
    if R is not None:a+=tl.load(R+id)
    tl.store(Y+id,a)


def rearrange(op,params):
    a,b,c,h,g,o,w,t=params
    n,k=op.w.shape
    old=64 if k==2048 and n in (4096,8192) else 128
    raw=op.w.view(n//op.G,k//old,op.G,old).transpose(1,2).reshape(n,k)
    op.w=raw.view(n//g,g,k//c,c).transpose(1,2).contiguous().reshape(n,k)
    op.G=g
    op.config=params

def select_tiles(b):
    kt={'q':(64,128,64,1,4096,1,4,5),'u':(32,256,64,1,128,1,4,4),
        'o':(32,128,64,1,2048,0,4,5),'d':(64,128,128,2,2048,1,4,3)}
    for group in b.ints:
        for key,item in group.items():
            rearrange(item.lin,kt[key])
    for l,q,v,a,d in b.cond.c.params:
        rearrange(q.lin,(32,256,64,1,128,1,4,4))
        rearrange(a.lin,(64,128,64,1,128,0,4,5))
        rearrange(d.lin,(64,128,128,2,128,1,4,3))
    rearrange(b.img_proj.lin,(64,128,128,1,128,1,4,3))
