"""Development screen only; promotion always uses run_all.sh."""
from runtime import *
from tests.reference import reference
from tests.run_tests import frames
from tests.gate import judge
import sys
@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.manual_seed(DEFAULT_SEED)
    m=Model(os.environ['CHECKPOINT'])
    n=fixed_noise()
    variants=sys.argv[1:]
    results={v:[] for v in variants}
    for i,pair in enumerate(frames()):
        if str(i) not in os.environ.get('TASKS','0123456789'):continue
        refs=[reference(m,o,n) for o in pair]
        for v in variants:
            rt=Runtime(m.path,(256,256),pair[0][LANG][0],model=m,variant=v,debug=True)
            for j,(o,r) in enumerate(zip(pair,refs)):
                y=np.concatenate(list(rt.infer(o,n).values()),-1)
                ms=rt.model_ms()
                row,g=judge(rt,o,n,r,y)
                z=[i,j,int(g['passed']),round(ms,3),*[round(float(x),5) for x in (g['prefill']['vl']['rel_err'],g['free']['relative_action'],g['free']['max_action'],g['free']['action_rmse'],row['teacher_forced']['kl_mean'],row['teacher_forced']['kl_p99'])]]
                results[v].append(z)
                if not g['passed']:print('miss',v,z)
            rt.close()
        print('done',i,flush=True)
    for v,rows in results.items():
        print('screen',v,len(rows),sum(r[2] for r in rows),np.median(rows,0)[3],np.max(rows,0)[4:].round(5).tolist())
    Path(os.environ['WORK'],'runs',variants[0]+'.screen.json').write_text(json.dumps(results))
main()
