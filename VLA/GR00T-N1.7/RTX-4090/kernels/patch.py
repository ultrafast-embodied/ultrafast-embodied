"""Patch projection with the channel grouping of the native 3D convolution."""
import torch
import triton
import triton.language as tl

@triton.jit
def _pad(X,Y):
    m=tl.program_id(0)
    i=tl.arange(0,1024)
    c=i%8
    v=tl.load(X+(m//4)*1536+c*512+(m%4)*128+i//8,c<3,0.)
    tl.store(Y+m*1024+i,v)

@triton.jit
def _proj(X,W,B,P,Y,BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
    pid=tl.program_id(0)
    m=pid//(1024//BN)*BM+tl.arange(0,BM)
    n=pid%(1024//BN)*BN+tl.arange(0,BN)
    k=tl.arange(0,BK)
    a=tl.full([BM,BN],0.,tl.float32)
    for i in range(4096//BK):
        x=tl.load(X+m[:,None]*4096+k[None,:])
        w=tl.load(W+n[:,None]*4096+k[None,:])
        a=tl.dot(x,tl.trans(w),a)
        k+=BK
    idx=m[:,None]*1024+n[None,:]
    b=tl.load(B+n)
    pos=tl.load(P+idx)
    v=(a.to(tl.bfloat16)+b[None,:]).to(tl.bfloat16)+pos
    tl.store(Y+idx,v)

class Patch:
    def __init__(self,layer,pos):
        self.bias=layer.bias
        self.pos=pos
        self.weight=torch.nn.functional.pad(layer.weight.reshape(1024,3,512).transpose(1,2),(0,5)).contiguous()
        self.cfg=(64,64,64,4,5)
    def __call__(self,x):
        y=torch.empty((512,1024),device=x.device,dtype=x.dtype)
        p=torch.empty((512,4096),device=x.device,dtype=x.dtype)
        _pad[(2048,)](x,p,num_warps=4)
        bm,bn,bk,nw,ns=self.cfg
        _proj[(512*1024//bm//bn,)](p,self.weight,self.bias,self.pos,y,bm,bn,bk,num_warps=nw,num_stages=ns)
        return y
