"""Check held frames against the independent eager reference without timing."""
import argparse, hashlib
from runtime import *
from tests.reference import reference
from tests.run_tests import frames,replay,exact
from tests.gate import judge,pooled

def new(m,obs,mode,debug=False):
    return Runtime(m.path,(256,256),obs[LANG][0],model=m,variant='base' if mode=='original' else mode,original=mode=='original',debug=debug)

@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--variant',required=True)
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args()
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_capability()==(8,9)
    torch.set_num_threads(1)
    torch.manual_seed(DEFAULT_SEED);np.random.seed(DEFAULT_SEED)
    m=Model(os.environ['CHECKPOINT'])
    modes=list(dict.fromkeys(['original','base',a.variant]))
    report=dict(variant=a.variant,seed=DEFAULT_SEED,passed=False,queued=bool(os.getenv('GPU_PROFILE_QUEUE_JOB')),
                gpu=torch.cuda.get_device_name(),tasks=[],rounds=0,
                weights_loaded=m.weights_loaded)
    tf=[]
    for task,obs in enumerate(frames()):
        noise=fixed_noise()
        refs=[reference(m,x,noise) for x in obs]
        record=dict(task=task,language=obs[0][LANG][0],gates=[],input_sha256=[],graphs={})
        record['reference_actions']=[r['out'].tolist() for r in refs]
        for x in obs:
            record['input_sha256'].append(hashlib.sha256(b''.join(x[k].tobytes() for k in sorted(x) if k!=LANG)+noise.view(torch.uint8).numpy().tobytes()).hexdigest())
        report['tasks'].append(record)
        for name in modes:
            rt=new(m,obs[0],name,True)
            record['graphs'][name]=rt.audit
            for j in [0,1,0]:
                if name=='original':
                    y=np.concatenate(list(rt.infer(obs[j],noise).values()),-1)
                else:y=replay(rt,obs[j],noise)
                if name in ['original','base']:exact(rt,y,refs[j])
                if j==0 and name==a.variant and len(record['gates'])==2:
                    np.testing.assert_array_equal(prev,y)
                    continue
                if name==a.variant:
                    if j==0:prev=y.copy()
                    row,gate=judge(rt,obs[j],noise,refs[j],y)
                    tf.append(row);record['gates'].append(gate)
            rt.close()
        a.out.write_text(json.dumps(report,indent=1))
    report['pooled']=pooled(tf)
    report['correctness_passed']=bool(len(tf)==20 and all(z['passed'] for row in report['tasks'] for z in row['gates'])
       and report['pooled']['passed'])
    report['passed']=report['correctness_passed']
    a.out.write_text(json.dumps(report,indent=1))
    if not report['passed']:
        raise SystemExit('Numerical checks failed. Inspect the per-frame and pooled results.')
if __name__=='__main__':main()
