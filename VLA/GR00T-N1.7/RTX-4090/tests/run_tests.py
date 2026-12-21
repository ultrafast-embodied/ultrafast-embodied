"""T1--T7, official reference, with two alternating frames per task."""
import inspect,ast,sys,hashlib
from runtime import *
from tests.reference import reference

def frames():
    for i in range(10):
        files=[Path(os.environ['ASSETS'])/'held_frames'/f't{i:02d}_i07_q{j:02d}.npz' for j in (0,8)]
        pair=[]
        for j,f in zip((0,8),files):
            with np.load(f,allow_pickle=False) as z:
                assert (int(z['task_id']),int(z['initial']),int(z['query']))==(i,7,j)
            obs=read_frame(f)
            pair.append(obs)
        assert pair[0][LANG]==pair[1][LANG] and all(not np.array_equal(pair[0]['video.'+k],pair[1]['video.'+k]) for k in VIEWS)
        yield pair

def addresses(rt):
    return [p.data_ptr() for p in rt.model.parameters()]+[x.data_ptr() for x in vars(rt).values() if isinstance(x,torch.Tensor)]

def structural(rt):
    startup=['KI','KS','KVp']+[f'KV.{i}' for i in range(24)]+['KVm']+[f'KT.{i}' for i in range(16)]+['KP']
    body=['KE']+[f'{b}.{i}' for i in range(32) for b in ('KA','KF')]+['KO','KU','KD']
    for part,names in [('startup',startup),('body',body)]:
        nn,roots,tails,*other=rt.audit[part]
        assert roots==tails==1 and not any(other)
        tags,counts=zip(*rt.segments[part])
        assert list(tags)==names and counts[0]==0,(part,tags,counts)
        assert all(b>a for a,b in zip(counts,counts[1:]+(nn,))),(part,counts)
    assert rt.step.item()==4 and rt.visited.tolist()==[0,250,500,750]

def replay(rt,obs,n):
    before=addresses(rt)
    mem=torch.cuda.memory_allocated()
    launches=rt.launches
    out=rt.infer(obs,n)
    assert rt.launches==launches+1
    assert mem==torch.cuda.memory_allocated() and before==addresses(rt)
    structural(rt)
    return np.concatenate([out[k] for k in KEYS],-1)

def exact(rt,y,r):
    for name,val in r.items():
        if name=='out':np.testing.assert_array_equal(y,val)
        else:
            got=getattr(rt,name)
            assert torch.equal(got,val),(name,torch.count_nonzero(got!=val).item(),(got-val).abs().max().item())

@torch.inference_mode()
def main():
    if not os.environ.get('GPU_PROFILE_QUEUE_JOB') and os.getenv('GROOT_EXCLUSIVE_GPU') != '1':
        raise RuntimeError('Reserve an exclusive GPU before running this test')
    torch.manual_seed(DEFAULT_SEED)
    torch.set_num_threads(1)
    m=Model(os.environ['CHECKPOINT'])
    functions=[getattr(n.func,'attr',None) for n in ast.walk(ast.parse(inspect.getsource(Runtime))) if isinstance(n,ast.Call)]
    assert not {'get_action','get_action_with_features','forward'}.intersection(functions)
    print('T1 PASS | independent execution loop')
    assert torch.cuda.get_device_capability()==(8,9) and torch.cuda.device_count()==1
    assert all(p.dtype==BF for p in m.parameters())
    print('T7 PASS |',torch.cuda.get_device_name(),m.weights_loaded,'tensors',TAG.value)
    results=[]
    for i,pair in enumerate(frames()):
        ns=[fixed_noise(),fixed_noise(DEFAULT_SEED+1)]
        rs=[reference(m,o,n) for o,n in zip(pair,ns)]
        rt=Runtime(m.path,(256,256),pair[0][LANG][0],model=m,debug=True)
        for j in [0,1,0]:
            y=replay(rt,pair[j],ns[j])
            exact(rt,y,rs[j])
        results.append(dict(task=i,graphs=rt.audit,blocks=rt.segments))
        print('task',i,'exact A/B/A',rt.a.seq,flush=True)
        rt.close()
    Path(os.environ['WORK'],'runs','stage1.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':main()
