"""x07 on width-8 verify only. A800 pipelines handle supported prefill shapes."""
from pathlib import Path
import ctypes, json, os, sys, hashlib
import server
from models import Dynamic
cfg=json.loads(Path(os.environ["LENTO_RUN_CONFIG"]).read_text())
assert os.environ["LENTO_INTEGRATED"]=="1"
sys.path.append(cfg["adapter"])
from planner import Planner, module
from graph_evidence import record
from launch_order import capture_order

class TargetPlanner(Dynamic):
    _kernels=Planner._kernels
    _save=Planner._save
    _verify=Planner._verify
    def __init__(self,*args,**kwargs):
        self._planner_owner=id(self)
        self.blocks=self.plugin=None
        self.mode="production"
        self.generations=1
        if cfg["source"]:
            src=Path(cfg["source"])
            lib=Path(cfg['plugin'])
            files=sorted(p for p in src.rglob('*') if p.suffix in {'.py','.cpp','.cu','.cuh','.h','.hpp'})
            h=hashlib.sha256()
            for f in files:
                h.update(str(f.relative_to(src)).encode()+b'\0')
                h.update(hashlib.sha256(f.read_bytes()).digest())
            assert h.hexdigest()==cfg['sha'] and hashlib.sha256(lib.read_bytes()).hexdigest()==cfg["library"]
            self.blocks=module(src)
            self.plugin=ctypes.CDLL(str(lib))
        super().__init__(*args,**kwargs)
        assert self.context==65280 and self.capacity==8192 and self.speculative and len(self.ranks)==8
        where=server.WORK
        (where/'planner_config.json').write_text(json.dumps(cfg,indent=2)+'\n')
        record(self,where/'width8.json')
        capture_order(self,where/'planner_order.json')

    def observer_engine(self,*,priority=0):
        obs=super().observer_engine(priority=priority)
        capture_order(obs,server.WORK/'observer_order.json')
        return obs

    def _forward(self, r, arena, verify=False, *, pipeline=None):
        if self.blocks is not None and (id(self)==self._planner_owner or os.environ["OBSERVER_X07"]=="1") and arena is None and verify:
            return self._verify(r)
        return super()._forward(r, arena, verify, pipeline=pipeline)

if __name__=='__main__':
    server.Dynamic=TargetPlanner
    server.serve()
