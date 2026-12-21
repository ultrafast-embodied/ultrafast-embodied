"""Publish an immutable passing snapshot. Never overwrite a previous trial."""
import json,shutil,time,sys
from pathlib import Path
stage,root,work=map(Path,sys.argv[1:])
r=json.loads((stage/'report.json').read_text())
assert r['passed']
perf=r['summary'][r['variant']]['median']
target=work/'checkpoints'/stage.name
prev=work/'best.json'
best=json.loads(prev.read_text()) if prev.is_file() else None
if best and not (perf[0]<best['ms'][0] and perf[1]<best['ms'][1]):
    print('pass without improvement',perf)
    sys.exit(0)
target.mkdir(parents=True)
shutil.copytree(stage/'evaluation/starter/runtime',target/'source code')
shutil.copytree(root/'scripts',target/'scripts')
(target/'scripts/variant').write_text(r['variant']+'\n')
shutil.copy2(stage/'report.json',target/'report.json')
shutil.copy2(work/'runs/stage1.json',target/'stage1.json')
start=work/'stage2_start'
when=int(start.read_text()) if start.exists() else stage.stat().st_ctime
if (work/'sub11/start').exists():
    when=int((work/'sub11/start').read_text())-1457
data=dict(name=stage.name,ms=perf,variant=r['variant'],elapsed_s=time.time()-when)
prev.write_text(json.dumps(data,indent=2))
(root/'scripts/variant').write_text(r['variant']+'\n')
(root/'record').mkdir(exist_ok=True)
with (root/'record/record.md').open('a',encoding='utf8') as f:
    f.write('\n* {} at {:.1f} min, CPU {:.4f} ms, model {:.4f} ms, {:.3f}x / {:.3f}x vs original GR00T.\n'.format(
       stage.name,data['elapsed_s']/60,*perf,*r['speedups']['original_gr00t']))
shutil.copy2(root/'record/record.md',target/'record.md')
print('checkpoint',data)
