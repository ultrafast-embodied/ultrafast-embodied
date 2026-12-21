import sys,json
from pathlib import Path
p=Path(sys.argv[1])
rows=[]
variants=set()
tasks={}
for f in sorted(p.glob('task-*.json')):
    r=json.loads(f.read_text())
    variants.add(r['variant'])
    assert r['chunk']==8 and r['max_steps']==520
    assert r['successes']==sum(e['success'] for e in r['episodes'])
    tasks[f.stem]=dict(successes=r['successes'],total=len(r['episodes']),queue=r['queue'])
    rows+=r['episodes']
assert len(variants)==1 and len(rows)==len(set((e['task'],e['episode']) for e in rows))
s=sum(x['success'] for x in rows)
print('Success',s,len(rows),s/len(rows))
(p/'summary.json').write_text(json.dumps(dict(variant=variants.pop(),successes=s,total=len(rows),success_rate=s/len(rows),
    tasks=tasks,episodes=rows),indent=2))
