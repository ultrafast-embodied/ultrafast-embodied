"""Action-space metrics for Ultrafast-Bench. The generic scorer code is unmodified."""
from pathlib import Path
import json,sys
import torch,numpy as np
U=Path(__file__).resolve().parent/'ultrafast'
sys.path.insert(0,str(U))
import checks,compare_lp,compare_prefill
from ab import paired_delta
LIMITS=json.loads((U.parent/'limits.json').read_text())

def logits(t):
    # Soft histogram of each continuous action on a fixed normalized grid.
    bins=torch.arange(-6.,6.01,0.125)
    return -0.5*((t.reshape(4,-1,1).float().cpu()-bins)/0.0625).square()

def rel(x,y):
    return float(np.linalg.norm(x-y)/max(np.linalg.norm(y),1e-12))

def judge(rt,obs,noise,r,y):
    th=LIMITS
    own=rt.history.clone()
    ref=r['history']
    assert torch.isfinite(own).all() and torch.isfinite(ref).all() and np.isfinite(y).all()
    assert torch.equal(rt.pix,r['pix']) and torch.equal(rt.state,r['state'])
    pre={}
    for key in ('backbone','vl','st'):
        v=getattr(rt,key).float().cpu()
        g=r[key].float().cpu()
        s=compare_prefill._step(g,7,2.0**-133)
        z=compare_prefill._metrics(v,g,s)
        z['limit']=th['prefill_'+key]
        z['passed']=z['valid'] and z['rel_err']<=z['limit']
        pre[key]=z
    # Re-inject the official input trajectory before each denoising step.
    states=[noise.cuda(),*ref[:-1].unbind()]
    predicted=rt.teacher(states)
    a=ref[:,:,0:16,:7]
    b=predicted[:,:,0:16,:7]
    assert torch.isfinite(predicted).all() and a.shape==b.shape==(4,1,16,7)
    ref_lp=logits(a)
    tf=compare_lp.tf_stats(dict(enumerate(ref_lp.flatten(0,1),1)),logits(b),449)
    per=((b-a).float().abs()<=0.05).float().flatten(1).mean(-1).tolist()
    free=own[:,:,0:16,:7].float().cpu().numpy()
    delta=y-r['out']
    fr=dict(relative_history=rel(free,a.float().cpu().numpy()),relative_action=rel(y,r['out']),
            max_action=float(abs(delta).max()),action_rmse=float(np.sqrt(np.mean(delta**2))))
    fr['passed']=all(0<=v<=th[k] for k,v in fr.items())
    report=dict(teacher_forced=tf,tf_accept=dict(mean=sum(per)/len(per),per_round=per),free_running=fr,complete=True)
    gate=checks.distribution_check(report,th)
    gate['passed']=bool(gate['passed'] and checks.free_running_ok(fr,0) and all(z['passed'] for z in pre.values()))
    return report,dict(gate=gate,prefill=pre,free=fr,passed=gate['passed'])

def pooled(rows):
    return checks.pooled_distribution_check(rows,LIMITS,len(rows))
