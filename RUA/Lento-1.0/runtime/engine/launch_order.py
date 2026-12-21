"""Read-only CUDA-driver evidence recorded once after construction and before service warmup."""
import ctypes as c
import json, traceback
from collections import Counter,deque
P=c.c_void_p
def ordered(rank,drv):
    def ok(rc):
        if rc: raise RuntimeError("CUDA graph metadata call %d" % rc)
    with rank.active():
        executable,graph=rank.graphs[8]
        raw=P(graph.raw_cuda_graph())
        n=c.c_size_t()
        ok(drv.cuGraphGetNodes(raw,None,c.byref(n)))
        data=(P*n.value)()
        ok(drv.cuGraphGetNodes(raw,data,c.byref(n)))
        ne=c.c_size_t()
        ok(drv.cuGraphGetEdges(raw,None,None,c.byref(ne)))
        a,b=(P*ne.value)(),(P*ne.value)()
        ok(drv.cuGraphGetEdges(raw,a,b,c.byref(ne)))
        before={i:[] for i in data}
        after={i:[] for i in data}
        for x,y in zip(a,b):
            before[y].append(x)
            after[x].append(y)
        degree={k:len(v) for k,v in before.items()}
        todo=deque([k for k in data if not degree[k]])
        topo=[]; parallel=False
        while todo:
            parallel |= len(todo)>1
            u=todo.popleft()
            topo.append(u)
            for v in after[u]:
                degree[v]-=1
                if not degree[v]:todo.append(v)
        assert len(topo)==len(data)
        index={j:i for i,j in enumerate(topo)}
        names=[];codes=[];cache={}
        for node in topo:
            t=c.c_int()
            ok(drv.cuGraphNodeGetType(P(node),c.byref(t)))
            if t.value==0:
                params=c.create_string_buffer(512)
                ok(drv.cuGraphKernelNodeGetParams(P(node),c.byref(params)))
                fn=P.from_buffer(params).value
                if fn not in cache:
                    nm=c.c_char_p()
                    ok(drv.cuFuncGetName(c.byref(nm),P(fn)))
                    cache[fn]=nm.value.decode()
                name=cache[fn]
            else:
                name={1:'MEMCPY',2:'MEMSET'}.get(t.value,'type-'+str(t.value))
            names.append(name);codes.append(t.value)
        assert int(rank.graph_table[8].item())==executable.value
        return dict(rank=rank.device,registered=True,parallel=bool(parallel),types=dict(Counter(codes)),
                    names=names,nonkernel=[i for i,t in enumerate(codes) if t],
                    edges=[[index[x],index[y]] for x,y in zip(a,b)] if parallel else [])
def capture_order(m,dest):
    try:
        drv=c.CDLL('libcuda.so.1')
        records=[ordered(r,drv) for r in m.ranks]
        dest.write_text(json.dumps(records,separators=(',',':'))+'\n')
        print('Graph order',dest.name,[(v['rank'],v['nonkernel']) for v in records],flush=True)
    except Exception:
        dest.with_suffix('.error').write_text(traceback.format_exc())
        traceback.print_exc()
