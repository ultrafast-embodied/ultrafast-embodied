import torch
import triton
import triton.language as tl
@triton.jit
def _fc1(X,W,B,T,U,M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,sw:tl.constexpr):
    i=tl.program_id(0)
    mi=i%(512//M) if sw else i//(4096//N)
    ni=i//(512//M) if sw else i%(4096//N)
    m=mi*M+tl.arange(0,M)
    n=ni*N+tl.arange(0,N)
    k=tl.arange(0,32)
    a=tl.full((M,N),0.,tl.float32)
    d=tl.full((M,N),0.,tl.float32)
    for i in range(16):
        if K==32:
            x=tl.load(X+m[:,None]*1024+k[None,:])
            y=tl.load(X+m[:,None]*1024+k[None,:]+32)
            w=tl.load(W+n[:,None]*1024+k[None,:])
            z=tl.load(W+n[:,None]*1024+k[None,:]+32)
        else:
            j=i*64+tl.arange(0,64)
            xx=tl.load(X+m[:,None]*1024+j[None,:])
            ww=tl.load(W+n[:,None]*1024+j[None,:])
            x,y=tl.split(tl.permute(tl.reshape(xx,(M,2,32)),(0,2,1)))
            w,z=tl.split(tl.permute(tl.reshape(ww,(N,2,32)),(0,2,1)))
        a=tl.dot(x,tl.trans(w),a)
        d=tl.dot(y,tl.trans(z),d)
        k+=64
    b=tl.load(B+n).to(tl.float32)
    idx=((a+b[None,:])+d).to(tl.bfloat16).to(tl.uint16,bitcast=True).to(tl.int32)
    out=tl.load(T+idx)
    tl.store(U+m[:,None]*4096+n[None,:],out)

def lut(act):
    return act(torch.arange(65536,device='cuda',dtype=torch.int32).to(torch.int16).view(torch.bfloat16))

def forward(l,x,t):
    f=l.linear_fc1
    u=torch.empty((512,4096),device=x.device,dtype=x.dtype)
    _fc1[(256,)](x,f.weight,f.bias,t,u,128,64,32,False,num_warps=4,num_stages=2)
    return l.linear_fc2(u)
