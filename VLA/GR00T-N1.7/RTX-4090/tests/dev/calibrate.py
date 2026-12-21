"""Reconstruct the two small channel statistics archives from four BF16 rollouts.

Always writes to a separate directory. The reference inputs come from task 0,
initial states 0..3 at frame 4. They are distinct from all benchmark pairs.
"""
import os
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from model import Model, LANG, BF, DEFAULT_SEED, fixed_noise, read_frame
from blocks import Blocks
from kernels.backbone import _qknorm, _gate, flash_attn_varlen_func
from tests.reference import reference


@triton.jit
def _rms(X,W,Y):
    row=tl.program_id(0)
    j=tl.arange(0,2048)
    x=tl.load(X+row*2048+j).to(tl.float32)
    r=tl.rsqrt(tl.sum(x*x,0)*(1./2048)+1e-6)
    w=tl.load(W+j)
    tl.store(Y+row*2048+j,(x*r).to(tl.bfloat16)*w)

def rms(x,l):
    y=torch.empty_like(x)
    _rms[(x.shape[1],)](x,l.weight,y,num_warps=4)
    return y


@torch.inference_mode()
def main():
    torch.manual_seed(DEFAULT_SEED)
    m = Model(os.environ["CHECKPOINT"])
    text, cond = defaultdict(list), defaultdict(list)
    output = Path(os.environ["WORK"])/"calibration"
    output.mkdir(exist_ok=True)
    handles = []
    for i,layer in enumerate(m.h.vl_self_attention.transformer_blocks):
        a = layer.attn1
        for key,lin in zip("qoud",[a.to_q,a.to_out[0],layer.ff.net[0].proj,layer.ff.net[2]]):
            def collect(module, args, name=str(i)+key):
                cond[name].append(args[0][0].float())
            handles.append(lin.register_forward_pre_hook(collect))

    for j in range(4):
        obs = read_frame(Path(os.environ["ASSETS"])/f"sim_frames/t00_i{j:02d}_f004.npz")
        ref = reference(m,obs,fixed_noise())
        cond["vl"].append(ref["vl"][0].float())
        b = Blocks(m,m.prepare(obs[LANG][0]),None,"base")
        f,deep = b.KVp(ref["pix"]),[]
        for i in range(24):
            f,t = b.KV(i,f)
            if t is not None:
                deep.append(t)
        x = b.KVm(f)
        L = b.a.seq
        for i,l in enumerate(m.l.layers):
            def mm(v,name,*layers):
                text[str(i)+name].append(v[0].clone())
                return F.linear(v,torch.cat([t.weight for t in layers]))
            a = l.self_attn
            y = mm(rms(x,l.input_layernorm),"q",a.q_proj,a.k_proj,a.v_proj)
            _qknorm[(3*L,)](y,a.q_norm.weight,a.k_norm.weight,*b.a.tr,num_warps=4,enable_fp_fusion=False)
            q,k,v = y.view(L,32,128).split([16,8,8],1)
            cu = b.a.tc
            z = flash_attn_varlen_func(q,k,v,cu,cu,L,L,causal=True)
            x = x+mm(z.reshape(1,L,2048),"o",a.o_proj)
            u = mm(rms(x,l.post_attention_layernorm),"u",l.mlp.gate_proj,l.mlp.up_proj)
            gate = torch.empty((1,L,6144),device=x.device,dtype=BF)
            _gate[(L*6,)](u,gate,num_warps=4)
            x = x+mm(gate,"d",l.mlp.down_proj)
            if i < len(deep):
                x.index_copy_(1,b.a.ix,x.index_select(1,b.a.ix)+deep[i][None])
    for h in handles:
        h.remove()

    for name, rows in [("cond",cond),("ranges",text)]:
        values = {}
        for key,parts in rows.items():
            x = torch.cat(parts).float()
            stat = x.square().mean(0).sqrt()
            if name == "ranges":
                stat = torch.stack([x.abs().amax(0),stat])
            values[key] = stat.cpu().numpy()
        filename = name+".npz"
        np.savez_compressed(output/filename,**values)
        saved = Path(__file__).resolve().parents[1]/"kernels"/filename
        with np.load(saved,allow_pickle=False) as expected:
            assert set(expected.files) == set(values)
            diff = max(float(np.max(np.abs(values[n]-expected[n]))) for n in values)
            print(output/filename,len(values),"max absolute difference",diff)
            assert diff == 0

if __name__=="__main__":
    main()
