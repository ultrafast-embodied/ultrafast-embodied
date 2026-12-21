"""CPU-only LIBERO adapter of Ultrafast-Bench dev/sol.py.
Static-byte lower bound at checkpoint precision. There is no inter-GPU sync.
"""
import os,json,argparse,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tests.ultrafast.sol import headers

def model(path,L,variant='base',packed=False):
    weights=headers(str(path))
    def size(*prefixes):
        return sum(v for k,v in weights.items() if k.startswith(prefixes))
    v='backbone.model.model.visual.'
    l='backbone.model.model.language_model.'
    h='action_head.'
    d=h+'model.'
    cat=lambda name:size(h+name+'.')//32
    attn=lambda n,k:n*k*2*2
    # The text embeddings, interpolated positions, and rotary grids are fixed.
    s={'KI':2*256*256*3,'KS':8*4+40*132*2,'KVp':size(v+'patch_embed.')+512*1024*2}
    for i in range(24):
        x=size(v+f'blocks.{i}.')+attn(512,1024)
        if i in (5,11,17):x+=size(v+f'deepstack_merger_list.{(i-5)//6}.')
        s[f'KV.{i}']=x
    s['KVm']=size(v+'merger.')+L*2048*2
    for i in range(16):
        s[f'KT.{i}']=size(l+f'layers.{i}.')+attn(L,1024)
    s['KP']=size(h+'vlln.',h+'vl_self_attention.')+cat('state_encoder')+4*attn(L,2048)
    s['KE']=4*(size(d+'timestep_encoder.')+cat('action_encoder')+40*1536*2)
    for i in range(32):
        b=d+f'transformer_blocks.{i}.'
        n=41 if i%2 else (L-128 if i%4==0 else 128)
        s[f'KA.{i}']=4*(size(b+'attn1.',b+'norm1.')+attn(n,1536))
        s[f'KF.{i}']=4*size(b+'ff.',b+'norm3.')
    s['KO']=4*(size(d+'proj_out_',d+'norm_out.')+cat('action_decoder'))
    s['KU']=4*40*132*4
    s['KD']=16*7*2
    # Reassign bytes that no longer occur inside the device tail. The
    # primary columns retain checkpoint precision. An additional estimate
    # reflects the actually stored FP8 matrices (including one FP32 scale).
    if variant!='base':
        for i in range(32):
            b=d+f'transformer_blocks.{i}.'
            ka=f'KA.{i}'
            kf=f'KF.{i}'
            s[ka]+=4*(3072*2-size(b+'norm1.'))
            kv=size(b+'attn1.to_k.',b+'attn1.to_v.')
            if i%2==0:
                s[ka]-=4*kv
                s['KP']+=kv
            if packed and variant == "4090_best":
                def saved(prefixes,matrices):
                    return sum(weights[b+x+'.weight']//2 for x in prefixes)-4*matrices
                if variant!='f8ff':
                    s[ka]-=4*saved(['attn1.to_q','attn1.to_out.0']+(['attn1.to_k','attn1.to_v'] if i%2 else []),2)
                if variant!='f8att':
                    s[kf]-=4*saved(['ff.net.0.proj','ff.net.2'],2)
                if 'txt' in variant and i%4==0:
                    s['KP']-=saved(['attn1.to_k','attn1.to_v'],1)
        s['KO']+=4*(3072*2-size(d+'proj_out_1.'))
        s['KE']+=4*(1536*2+40*1536*2-size(d+'timestep_encoder.'))
        if 'time' in variant:
            s['KE']-=4*weights[h+'action_encoder.W2.W']//32//2
    if variant == "4090_best":
        # The previous FFN epilogue produces each next AdaLN. An affine
        # composition has the shape of W1 or proj_out_2, respectively.
        for i in range(1, 32):
            s[f"KA.{i}"] -= 4 * 3072 * 2
            s[f"KF.{i-1}"] += 4 * 3072 * 2
        s["KE"] = 4 * (cat("action_encoder.W3") +
                       weights[h+"action_encoder.W1.W"] // 32 + 2 * 40 * 1536 * 2)
        s["KO"] = 4 * (size(d+"proj_out_2.", d+"norm_out.") + 3072*2 +
                       cat("action_decoder.layer2"))
        if packed:
            # Conv uses a padded channel dimension of 8. INT8 projections
            # store one FP32 inverse scale per input channel and one FP32
            # weight scale per output channel, after merging projections.
            s["KVp"] += weights[v+"patch_embed.proj.weight"] * 5 // 3
            def int8_saving(prefix, names, channels):
                storage = sum(weights[prefix+name+".weight"] for name in names)
                return storage//2 - 4 * channels
            for i in range(16):
                names = ["self_attn."+x+"_proj" for x in "qkvo"]
                names += ["mlp.gate_proj", "mlp.up_proj"]
                io = (2048+4096) + (2048+2048) + (2048+12288)
                if i:
                    names.append("mlp.down_proj")
                    io += 6144+2048
                s[f"KT.{i}"] -= int8_saving(l+f"layers.{i}.",names,io)
            for i in range(4):
                names = ["attn1.to_"+x for x in ("q","k","v","out.0")]
                names += ["ff.net.0.proj", "ff.net.2"]
                io = (2048+6144) + (2048+2048) + 2*(2048+8192)
                s["KP"] -= int8_saving(h+f"vl_self_attention.transformer_blocks.{i}.",names,io)
            for i in range(0,32,2):
                s["KP"] -= int8_saving(d+f"transformer_blocks.{i}.",
                                        ["attn1.to_k", "attn1.to_v"],3072)
            s["KP"] += 2*2048*4
    return s

def report(p,bw=1.008):
    sizes=model(os.environ['CHECKPOINT'],p['seq'],p['variant'])
    real=model(os.environ['CHECKPOINT'],p['seq'],p['variant'],True)
    assert sizes.keys()==p['blocks'].keys()
    def row(k,s,t):
        sol=s/1e9/bw
        stored=real[k] if k in real else sum(v for key,v in real.items() if key.split('.')[0]==k)
        adjusted=stored/1e9/bw
        return dict(block=k,ms=t,bytes=int(s),sol_ms=sol,ratio=t/sol,packed_bytes=stored,packed_sol_ms=adjusted,packed_ratio=t/adjusted)
    rows=[row(k,v,p['blocks'][k]) for k,v in sizes.items()]
    fam=[row(k,sum(v for name,v in sizes.items() if name.split('.')[0]==k),t) for k,t in p['families'].items()]
    return dict(families=fam,blocks=rows,bw_TBs=bw,variant=p['variant'],seq=p['seq'])
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--measured',type=Path)
    ap.add_argument('--seq',type=int,default=149)
    ap.add_argument('--hbm-tbps',type=float,default=1.008)
    ap.add_argument('--out',type=Path)
    args=ap.parse_args()
    if not args.measured:
        print(json.dumps(model(os.environ['CHECKPOINT'],args.seq),indent=1))
    else:
        res=report(json.loads(args.measured.read_text()),args.hbm_tbps)
        if args.out:args.out.write_text(json.dumps(res,indent=1))
        for x in res['families']:
            print('{block:5s} {ms:8.4f} {sol_ms:8.4f} {ratio:7.2f}'.format(**x))
