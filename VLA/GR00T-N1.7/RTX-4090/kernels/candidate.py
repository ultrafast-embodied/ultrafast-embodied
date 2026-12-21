"""Block implementations. All per-frame caches are produced within startup."""
from blocks import Blocks
import torch
import torch.nn.functional as F
from torch import bfloat16 as BF
import triton
import triton.language as tl

@triton.jit
def _adaptive(X,A,Step,Out,N:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)
    j=tl.arange(0,B)
    k=tl.load(Step)
    m=j<N
    x=tl.load(X+i*N+j,m,0.).to(tl.float32)
    d=tl.where(m,x-tl.sum(x,0)/N,0.)
    r=tl.rsqrt(tl.sum(d*d,0)/N+1.e-5)
    scale=tl.load(A+(2*k)*N+j,m,0.).to(tl.float32)
    shift=tl.load(A+(2*k+1)*N+j,m,0.).to(tl.float32)
    norm=(d*r).to(tl.bfloat16).to(tl.float32)
    y=(norm*scale).to(tl.bfloat16).to(tl.float32)+shift
    tl.store(Out+i*N+j,y,m)

def ada(x,a,step):
    y=torch.empty_like(x)
    _adaptive[(x.numel()//1536,)](x,a,step,y,1536,2048,num_warps=4)
    return y

def pack(*ls):
    return torch.cat([l.weight for l in ls]),torch.cat([l.bias for l in ls])

def select(l,x):
    return torch.mm(x.view(-1,x.shape[-1]),l.W[2]).unsqueeze(0)+l.b[2]

def mlp(module,x):
    return select(module.layer2,F.relu(select(module.layer1,x)))

from .backbone import Backbone
from .split import project,up,down
from .dit import _sdpa8,_ada8,_preff,FP8Linear,F8

@triton.jit
def _condition_act(X,Tau,Step,Y):
    i=tl.program_id(0)*512+tl.arange(0,512)
    k=tl.load(Step)
    u=tl.load(X+i)+tl.load(Tau+k*61440+i)
    v=u.to(tl.float32)
    tl.store(Y+i,v*tl.sigmoid(v))

@triton.jit
def _join(X,Pos,State,Y):
    i=tl.program_id(0)
    j=tl.arange(0,512)
    if i<3:
        tl.store(Y+i*512+j,tl.load(State+i*512+j))
    else:
        k=(i-3)*512+j
        tl.store(Y+i*512+j,tl.load(X+k)+tl.load(Pos+k))

class Optimized(Backbone,Blocks):
    """Frozen ABI. All data depending on the observation are computed in graph."""
    def __init__(self,m,a,step,variant):
        super().__init__(m,a,step,variant)
        if variant != "4090_best":
            raise ValueError("Use the dense 4090 benchmark overlay or base")
        self.rev = 37
        key = variant
        self.deep_stream = torch.cuda.Stream()
        self.pending = []
        # Only weights and tables derived from this checkpoint are shared.
        # Prompt, image features, request K/V and all output storage stay private.
        cached=getattr(m,'_packed_groot',None)
        if cached is not None and cached[0]==key:
            torch.cuda.current_stream().wait_event(cached[1])
            vars(self).update(cached[2])
            self.kv={}
            from .patch import Patch
            self.pe = Patch(self.m.v.patch_embed.proj, self.a.pe)
            return
        if cached is not None:
            del m._packed_groot
            del cached
        self.qa, self.ff, self.out = {}, {}, {}
        self.mod={}
        self.times=torch.arange(4,device='cuda')*250
        self.te=torch.cat([self.d.timestep_encoder(t.view(1)) for t in self.times])
        enc=self.h.action_encoder
        self.tau=enc.pos_encoding(self.times[:,None].expand(-1,40)).to(BF)
        self.pos=self.h.position_embedding(m.pos)
        for i,b in enumerate(self.d.transformer_blocks):
            A=b.attn1
            if i%2:
                self.qa[i]=FP8Linear(*pack(A.to_q,A.to_k,A.to_v),4)
            else:
                self.qa[i]=FP8Linear(A.to_q.weight,A.to_q.bias,4)
            self.out[i]=FP8Linear(A.to_out[0].weight,A.to_out[0].bias,4)
            u,v=b.ff.net[0].proj,b.ff.net[2]
            # Dense projections only, including all 6,144 GELU channels.
            assert u.weight.shape == (6144, 1536) and v.weight.shape == (1536, 6144)
            assert self.qa[i].w.shape == (4608 if i % 2 else 1536, 1536)
            self.ff[i] = FP8Linear(u.weight, u.bias, 8), FP8Linear(v.weight, v.bias, 4)
            z=torch.cat([b.norm1.linear(F.silu(t[None])) for t in self.te])
            sc,sh=z.chunk(2,-1)
            self.mod[i]=torch.cat([1+sc,sh],-1)
        assert len(self.ff) == len(self.qa) == len(self.out) == 32
        sh,sc=torch.cat([self.d.proj_out_1(F.silu(t[None])) for t in self.te]).chunk(2,-1)
        self.mod['out']=torch.cat([1+sc,sh],-1)
        self.kv={}
        self.setup_vlm()
        from .condition import Condition
        self.cond = Condition(self.h)

        # The sinusoid is input-independent; project its half of W2 once.
        self.tau_bias=(self.tau@enc.W2.W[2,1536:])+enc.W2.b[2]
        self.wb=enc.W3.W[2].T.contiguous()

        # Each modality has eight K,V pairs. Only the projections of a new
        # observation are reused over its own four denoising iterations.
        def join(indices):
            layers = [self.d.transformer_blocks[i].attn1 for i in indices]
            pairs = [m for z in layers for m in (z.to_k, z.to_v)]
            return self.cond.make_rot(*pack(*pairs), "vl")

        self.img_proj = join(range(2,32,4))
        self.txt_proj = join(range(0,32,4))
        if self.rev:
            from .epilogue import Cond
            self.cond=Cond(self.cond,self.lut,self.rev>=16)
        # Category 2, LIBERO. Compose only affine maps adjacent in the model.
        a1, a2 = enc.W1, enc.W2
        c = a2.W[2,:1536].T.contiguous().float().T
        self.ce = (a1.W[2].float() @ c).T.contiguous().to(BF)
        self.tau_bias = (self.tau_bias.float() + a1.b[2].float() @ c).to(BF)
        a = self.d.proj_out_2
        b = self.h.action_decoder.layer1
        self.co = (a.weight.T.float() @ b.W[2].float()).T.contiguous().to(BF)
        self.bo = (a.bias.float() @ b.W[2].float() + b.b[2]).to(BF)

        if self.rev>=11:
            from .io import IO
            self.io=IO(self)

        if self.rev>=35:
            from .int8 import select_tiles
            select_tiles(self)
        def reformat(op, group):
            n, k = op.w.shape
            op.w = op.w.view(n//group, group, k//128, 128).transpose(1,2).contiguous().view(n,k)
            op.G = group

        for i in range(32):
            reformat(self.qa[i], 32 if i%2 else 384)
            reformat(self.out[i], 512)
            reformat(self.ff[i][0], 256)
            reformat(self.ff[i][1], 32)
        share={k:v for k,v in vars(self).items() if k not in ('m','a','step','h','d','variant','kv','pe','deep_stream','pending')}
        m._packed_groot=key,torch.cuda.current_stream().record_event(),share

    def KP(self,x,state):
        if self.rev>=12:
            self.deep_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.deep_stream):
                st=mlp(self.h.state_encoder,state)
        vl=self.cond(self.h.vlln(x))
        img=vl.index_select(1,self.a.ix)
        text = vl.index_select(1, self.a.text)
        for i, k in enumerate(self.img_proj(img).chunk(8,-1)):
            self.kv[4*i+2] = k.chunk(2,-1)
        for i, k in enumerate(self.txt_proj(text).chunk(8,-1)):
            self.kv[4*i] = k.chunk(2,-1)
        if self.rev>=12:
            torch.cuda.current_stream().wait_stream(self.deep_stream)
            return vl,st,None
        return vl, mlp(self.h.state_encoder,state), None

    def KE(self, actions, t, state):
        if self.rev>=11:
            z=self.io.first(actions,self.step,(16,32,64,4,2))
            return self.io.fc(z,1,(16,64,64,4,4),state),None
        u = F.linear(actions, self.ce)
        a = torch.empty_like(u)
        _condition_act[(120,)](u, self.tau_bias, self.step, a)
        f = F.linear(a, self.wb, self.h.action_encoder.W3.b[2])
        y = torch.empty((1,41,1536),device=f.device,dtype=f.dtype)
        _join[(123,)](f, self.pos, state, y)
        return y, None

    def KA(self, i, x, temb, vl):
        if i:
            z = self.next_z
        else:
            z = torch.empty((41,1536),device=x.device,dtype=F8)
            _ada8[(53,)](x,self.mod[0],self.step,z,1536,2048,self.qa[0].w,1)
        if i%2==0:
            from .cross import _cross
            q=self.qa[i]
            k,v=self.kv[i]
            y=torch.empty_like(z)
            L=k.shape[-2]
            _cross[(32,3 if self.rev>=19 else 4)](z,q.w,q.bias,q.scale,k,v,y,L,k.stride(-2),16,triton.next_power_of_2(L),
                 128,384,self.out[i].w,1,num_warps=4,num_stages=4)
            return project(y,self.out[i],x,16,64,128,4,5).view(1,41,1536)
        q = project(z, self.qa[i], None, 16, 64, 128, 4, 4)
        if i%2:
            q,k,v = q.chunk(3,-1)
        else:
            k,v = self.kv[i]
        y = torch.empty_like(z)
        L = k.shape[-2]
        _sdpa8[(32,5 if self.rev>=19 else 4)](q,k,v,y,L,q.stride(-2),k.stride(-2),16,
                       triton.next_power_of_2(L),self.out[i].w,3,
                       num_warps=8 if i%4==2 else 4)
        return project(y, self.out[i], x, 16,64,128,4,5).view(1,41,1536)

    def KF(self, i, x):
        a,b = self.ff[i]
        z = torch.empty((41,1536),device=x.device,dtype=F8)
        _preff[(137,)](x,z,1536,2048,a.w,2,num_warps=8)
        u = up(z,a,None,32,32,128,4,3)
        if i == 31:
            return down(u,b,x,3,32,32,128,2,3)
        # Reuse the partial-sum reduction to emit the next layer's AdaLN input.
        from .split import _partial
        from .dit import _merge_norm
        p = torch.empty((3,41,1536),device=x.device,dtype=torch.float32)
        _partial[(288,)](u,b.w,p,1536,6144,3,32,32,128,b.G,num_warps=4,num_stages=3)
        y = torch.empty_like(x)
        self.next_z = torch.empty_like(z)
        w = self.qa[i+1].w
        c = 2 if i%2==0 else 3
        _merge_norm[(41+(w.size(0)//128)*c,)](p,x,b.bias,b.scale,y,self.mod[i+1],
                                               self.step,self.next_z,w,c,num_warps=16)
        return y

    def KO(self, x, temb):
        x = ada(x, self.mod['out'], self.step)
        if self.rev>=11:
            h=self.io.fc(x[:,1:],2,(16,32,128,4,4))
            return self.io.fc(h,3,(16,16,64,2,4))
        q = F.relu(F.linear(x[:,1:], self.co, self.bo))
        return select(self.h.action_decoder.layer2, q)

    def KU(self,actions,v,strength):
        if self.rev>=11:
            from .io import _euler
            y=torch.empty_like(actions)
            _euler[(42,)](actions,v,y,num_warps=1)
            return y
        return actions+0.25*v
