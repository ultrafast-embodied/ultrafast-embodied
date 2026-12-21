"""Adapted from Ultrafast-Bench graph_profile.py. Time in the actual device-launch
graphs with %globaltimer markers at block boundaries, including all tail launches.
"""
import argparse
from collections import defaultdict
from runtime import *
from tests.ultrafast import graph_profile as upstream

def breakdown(rt):
    stamps=rt.samples.tolist()
    end=rt.ts[1].item()
    names=[];ticks=[]
    for i,row in enumerate(stamps):
        labels=rt.marks['body' if i else 'startup']
        names.extend(labels)
        ticks.extend(row[:len(labels)])
    elapsed=np.diff(ticks+[end])
    assert np.all(elapsed>0)
    blocks=defaultdict(float)
    for key,value in zip(names,elapsed):blocks[key]+=float(value)/1e6
    return blocks

def family(key):
    return upstream.family(key.split('.')[0])

@torch.inference_mode()
def profile(m,obs,n,variant,rounds):
    rt=Runtime(m.path,(256,256),obs[LANG][0],model=m,variant=variant,profile=True)
    for _ in range(5):rt.infer(obs,n)
    rows=[]
    for _ in range(rounds):
        rt.infer(obs,n)
        rows.append(breakdown(rt))
    def visits(row):
        fam=defaultdict(float)
        for key,x in row.items():fam[family(key)]+=x
        return fam
    fams=[visits(row) for row in rows]
    med=lambda rs:{k:float(np.median([r[k] for r in rs])) for k in rs[0]}
    res=dict(variant=variant,seq=rt.a.seq,rounds=rounds,ms=float(np.median([sum(r.values()) for r in rows])),
             blocks=med(rows),families=med(fams),audit=rt.audit,segments=rt.segments,method='in-graph globaltimer, layer totals over 4 steps in ms')
    rt.close()
    return res

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--variant',default='base');ap.add_argument('--rounds',type=int,default=21)
    ap.add_argument('--out',type=Path);args=ap.parse_args()
    torch.manual_seed(DEFAULT_SEED)
    model=Model(os.environ['CHECKPOINT'])
    assets=Path(os.environ['ASSETS'])
    frame=assets/'sim_frames/t00_i00_f004.npz'
    if not frame.is_file():
        frame=assets/'held_frames/t00_i07_q00.npz'
    obs=read_frame(frame)
    res=profile(model,obs,fixed_noise(),args.variant,args.rounds)
    res['sample']=frame.name
    print('profile',args.variant,res['ms'],{k:round(x,4) for k,x in res['families'].items()})
    path=args.out or Path(os.environ['WORK'],'runs',args.variant+'.profile.json')
    path.write_text(json.dumps(res,indent=2))
