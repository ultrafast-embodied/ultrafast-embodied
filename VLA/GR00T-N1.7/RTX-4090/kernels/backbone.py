"""Qwen3-VL vision and language kernels. Keep the original varlen attention geometry."""
import torch
from flash_attn import flash_attn_varlen_func,flash_attn_func
import triton
import triton.language as tl

@triton.jit
def _qknorm(X,Q,K,C,S):
    p=tl.program_id(0)
    row=p//3
    h=p%3
    j=tl.arange(0,64)
    heads=tl.arange(0,8)
    ptr=X+row*4096+h*1024+heads[:,None]*128+j[None,:]
    lo=tl.load(ptr).to(tl.float32)
    hi=tl.load(ptr+64).to(tl.float32)
    r=tl.rsqrt(tl.sum(lo*lo+hi*hi,1)*(1./128)+1e-6)
    w=tl.where(h<2,tl.load(Q+j),tl.load(K+j)).to(tl.float32)
    z=tl.where(h<2,tl.load(Q+j+64),tl.load(K+j+64)).to(tl.float32)
    a=((lo*r[:,None]).to(tl.bfloat16).to(tl.float32)*w[None,:]).to(tl.bfloat16).to(tl.float32)
    b=((hi*r[:,None]).to(tl.bfloat16).to(tl.float32)*z[None,:]).to(tl.bfloat16).to(tl.float32)
    cs=tl.load(C+row*128+j).to(tl.float32)
    sn=tl.load(S+row*128+j).to(tl.float32)
    u=(a*cs[None,:]).to(tl.bfloat16).to(tl.float32)-(b*sn[None,:]).to(tl.bfloat16).to(tl.float32)
    v=(b*cs[None,:]).to(tl.bfloat16).to(tl.float32)+(a*sn[None,:]).to(tl.bfloat16).to(tl.float32)
    tl.store(ptr,u)
    tl.store(ptr+64,v)

@triton.jit
def _gate(X,Y):
    i=tl.program_id(0)
    j=tl.arange(0,1024)
    off=(i//6)*12288+i%6*1024+j
    a=tl.load(X+off).to(tl.float32)
    b=tl.load(X+off+6144)
    tl.store(Y+i*1024+j,(a*tl.sigmoid(a)).to(tl.bfloat16)*b)

@triton.jit
def _inject(X,Deep,I):
    pid=tl.program_id(0)
    j=tl.arange(0,1024)
    row=tl.load(I+pid//2)
    off=row*2048+(pid%2)*1024+j
    x=tl.load(X+off)
    t=tl.load(Deep+pid*1024+j)
    tl.store(X+off,x+t)

@triton.jit
def _vision_qkv(X,W,B,C,S,U,M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,sw:tl.constexpr,G:tl.constexpr=4,P:tl.constexpr=2,MODE:tl.constexpr=0):
    i=tl.program_id(0)
    mi=i%(512//M) if sw else i//(3072//N)
    ni=i//(512//M) if sw else i%(3072//N)
    m=mi*M+tl.arange(0,M)
    n=ni*N+tl.arange(0,N)
    k=tl.arange(0,K)
    acc=tl.full((M,N),0.,tl.float32)
    for i in range(1024//K):
        x=tl.load(X+m[:,None]*1024+k[None,:])
        w=tl.load(W+n[:,None]*1024+k[None,:])
        acc=tl.dot(x,tl.trans(w),acc)
        k+=K
    b=tl.load(B+n).to(tl.float32)
    v=(acc+b[None,:]).to(tl.bfloat16)
    if ni<(2048//N):
        d=tl.arange(0,N//2)
        j=m[:,None]*64+(d%32)[None,:]
        c=tl.load(C+j).to(tl.float32)
        s=tl.load(S+j).to(tl.float32)
        aa,bb=tl.split(tl.permute(tl.reshape(v,(M,N//(2*P),2,P)),(0,1,3,2)).reshape(M,N//2,2))
        a=aa.to(tl.float32)
        z=bb.to(tl.float32)
        p=a*c-z*s
        q=z*c+a*s
        if MODE==0:
            v=tl.permute(tl.reshape(tl.join(p,q),(M,N//64,32,2)),(0,1,3,2)).reshape(M,N).to(tl.bfloat16)
        else:
            h=(m//256)[:,None]*48+((ni*(N//64)+d//32))[None,:]
            off=((h//G)*256*G+(h%G))*64+(m%256)[:,None]*64*G+(d%32)[None,:]
            tl.store(U+off,p)
            tl.store(U+off+32,q)
            return
    h=(m//256)[:,None]*48+(n//64)[None,:]
    tl.store(U+((h//G)*256*G+(h%G))*64+(m%256)[:,None]*64*G+(n%64)[None,:],v)

@triton.jit
def _out(X,W,B,U,KK:tl.constexpr,NN:tl.constexpr,M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,sw:tl.constexpr):
    i=tl.program_id(0)
    mi=i%(512//M) if sw else i//(NN//N)
    ni=i//(512//M) if sw else i%(NN//N)
    m=mi*M+tl.arange(0,M)
    n=ni*N+tl.arange(0,N)
    k=tl.arange(0,K)
    acc=tl.full((M,N),0.,tl.float32)
    for i in range(KK//K):
        x=tl.load(X+m[:,None]*KK+k[None,:])
        w=tl.load(W+n[:,None]*KK+k[None,:])
        acc=tl.dot(x,tl.trans(w),acc)
        k+=K
    b=tl.load(B+n).to(tl.float32)
    v=(acc+b[None,:]).to(tl.bfloat16)
    tl.store(U+m[:,None]*NN+n[None,:],v)

class Backbone:
    def setup_vlm(self):
        from .qtext import setup
        from .vision import norm
        from .patch import Patch
        setup(self)
        from .mlp import lut
        self.lut=lut(self.m.v.blocks[0].mlp.act_fn)
        self.norm = norm
        from .vision import build
        self.warm=build("warm")
        self.qrot=[]
        def shuffle(t):
            h=t[:2048].view(32,2,4,8,-1).transpose(1,2).reshape_as(t[:2048])
            return torch.cat([h,t[2048:]])
        for layer in self.m.v.blocks:
            q=layer.attn.qkv
            self.qrot.append((shuffle(q.weight),shuffle(q.bias)))
        self.pe = Patch(self.m.v.patch_embed.proj, self.a.pe)

    def KVp(self, pix):
        return self.pe(pix)

    def KV(self,i,x):
        v=self.m.v
        b=v.blocks[i]
        a=b.attn
        qin=(self.qnext if i else self.norm(x,b.norm1)[1])
        t=torch.empty((512,3072),device=qin.device,dtype=qin.dtype)
        _vision_qkv[(384,)](qin,*self.qrot[i],*self.a.vr,t,64,64,64,True,4,8,1,num_warps=4,num_stages=3,enable_fp_fusion=False)
        q,k,w=t.view(2,256,3,16,64).unbind(2)
        if self.rev>=15:
            from .attention import vision_attention
            y=vision_attention(t)
        else:
            y=flash_attn_func(q,k,w)
        u=torch.empty_like(x)
        _out[(128,)](y,a.proj.weight,a.proj.bias,u,1024,1024,64,64,32,True,num_warps=4,num_stages=3,enable_fp_fusion=False)
        x, act = self.norm(u, b.norm2, x)
        from .mlp import forward
        ff = b.mlp(act) if self.lut is None else forward(b.mlp,act,self.lut)
        if i < 23:
            from model import stream,arg
            u=torch.empty_like(x)
            self.qnext=torch.empty_like(x)
            n=v.blocks[i+1].norm1
            self.warm.run(stream(),*[arg(a) for a in (ff,x,n.weight,n.bias,u,self.qnext,self.qrot[i+1][0])])
            x=u
        else:
            x = x + ff
        deep=None
        if i in v.deepstack_visual_indexes:
            fn=v.deepstack_merger_list[v.deepstack_visual_indexes.index(i)]
            if self.deep_stream is None:
                deep=fn(x)
            else:
                self.deep_stream.wait_stream(torch.cuda.current_stream())
                self.pending.append(x)
                with torch.cuda.stream(self.deep_stream):
                    deep=fn(x)
        return x,deep

    def KT(self,i,x,deep):
        if i==0 and self.deep_stream is not None:
            torch.cuda.current_stream().wait_stream(self.deep_stream)
            self.pending.clear()
        b=self.m.l.layers[i]
        a=b.self_attn
        L=self.a.seq
        d = self.ints[i]
        y = d["q"](x, b.input_layernorm)
        _qknorm[(3*L,)](y,a.q_norm.weight,a.k_norm.weight,*self.a.tr,num_warps=4,enable_fp_fusion=False)
        q,k,v=y.view(L,32,128).split([16,8,8],1)
        cu=self.a.tc
        if self.rev>=16:
            from .attention import text_attention
            z=text_attention(y,L)
        else:
            z=flash_attn_varlen_func(q,k,v,cu,cu,L,L,causal=True)
        z=z.reshape(1,L,2048)
        x = d["o"](z, res=x)
        u = d["u"](x, b.post_attention_layernorm)
        if "d" in d:
            x = d["d"](u, res=x)
        else:
            gate = torch.empty((1,L,6144),device=x.device,dtype=x.dtype)
            _gate[(L*6,)](u,gate,num_warps=4)
            x = x + b.mlp.down_proj(gate)
        if i < len(deep):
            _inject[(256,)](x,deep[i],self.a.ix,num_warps=4)
        return x
