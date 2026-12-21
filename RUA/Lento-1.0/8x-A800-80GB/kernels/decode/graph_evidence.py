"""Read CUDA graph metadata on the host after capture and before any measured pass."""
import ctypes as c
from collections import Counter
import json,os,sys
P=c.c_void_p
def record(engine,path):
    drv=c.CDLL('libcuda.so.1')
    def ok(x):
        if x:raise RuntimeError(f"graph query returned CUDA status {x}")
    evidence=[]
    for r in engine.ranks:
        with r.active():
            executable,graph=r.graphs[8]
            addr=P(graph.raw_cuda_graph())
            n=c.c_size_t()
            ok(drv.cuGraphGetNodes(addr,None,c.byref(n)))
            data=(P*n.value)()
            ok(drv.cuGraphGetNodes(addr,data,c.byref(n)))
            kinds=Counter()
            names=Counter()
            cache={}
            params=c.create_string_buffer(512)
            for node in data:
                kind=c.c_int()
                ok(drv.cuGraphNodeGetType(P(node),c.byref(kind)))
                kinds[kind.value]+=1
                if kind.value!=0:continue
                ok(drv.cuGraphKernelNodeGetParams(P(node),c.byref(params)))
                fn=P.from_buffer(params).value
                if fn not in cache:
                    nm=c.c_char_p()
                    ok(drv.cuFuncGetName(c.byref(nm),P(fn)))
                    cache[fn]=nm.value.decode(errors='replace')
                names[cache[fn]]+=1
            registered=int(r.graph_table[8].item())==executable.value
            evidence.append(dict(rank=r.device,nodes=n.value,kinds=kinds,registered=registered,names=names))
    summary=dict(phase="production",generation=engine.generations,plugin=engine.plugin._name if engine.plugin else None,
                 process=os.getpid(),width=8,ranks=evidence,
                 schedulers=[x for x in ('vllm','sglang') if x in sys.modules])
    path.write_text(json.dumps(summary,indent=1)+'\n')
    print('Width-8 nodes',[(q['nodes'],q['registered']) for q in evidence],flush=True)
