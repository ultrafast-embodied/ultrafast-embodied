from model import stream,arg
import torch
from .condition import flash_attn_func
from .vision import build
lib=build("lex")
class Cond:
    def __init__(self,c,lut,fused):
        self.fused=fused
        self.c=c
        self.tbl=lut
        self.p=0
        self.lib=lib
    def rot(self,x,op,norm=None,r=None):
        m=x.size(1)
        q=torch.empty((m,op.d),device=x.device,dtype=torch.int8)
        a=torch.empty(m,device=x.device,dtype=torch.float32)
        mode=4 if norm is not None else op.mode
        w=op.lin.w
        val=min(w.numel()//(m*128),self.p)
        self.lib.layers(stream(),arg(x),arg(norm.weight if norm else None),arg(op.inv),arg(q),arg(a),m,mode,
            arg(norm.bias if norm else None),arg(self.tbl),arg(w),val)
        return op.lin((q,a),r)
    def __call__(self,x):
        l=x.size(1)
        for b,att,o,up,down in self.c.params:
            y=self.rot(x,att,b.norm1).view(1,l,3,b.attn1.heads,-1)
            if self.fused:
                from .attention import condition_attention
                z=condition_attention(y)
            else:z=flash_attn_func(*y.unbind(2))
            x=self.rot(z.reshape(1,l,2048),o,r=x)
            u=self.rot(x,up,b.norm3)
            x=self.rot(u,down,r=x)
        return x
