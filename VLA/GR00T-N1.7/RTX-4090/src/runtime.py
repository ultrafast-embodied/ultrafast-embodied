"""Static two-graph execution. Numerical work is isolated in the block provider."""
import time
from model import *
from kernels import make

class Runtime:
    @torch.inference_mode()
    def __init__(self,checkpoint,image_size,prompt,*,model=None,variant='base',original=False,profile=False,debug=False):
        assert tuple(image_size)==(256,256)
        assert not original or variant=='base'
        self.model=m=model if model is not None else Model(checkpoint)
        assert m.path==Path(checkpoint).resolve()
        self.original,self.profile,self.debug=original,profile,debug
        self.prompt=prompt
        self.variant=variant
        self.s=torch.cuda.Stream()
        self.s.wait_stream(torch.cuda.current_stream())
        self.launches=0
        self.exec=ct.c_void_p()
        self.audit={}
        self.segments={}
        self.marks={}
        self.trace=False
        with torch.cuda.stream(self.s):
            self.a=m.prepare(prompt)
            def alloc(*size,dt=BF):
                return torch.zeros(size,device='cuda',dtype=dt)
            self.step=alloc(1,dt=torch.int32)
            self.t=alloc(1,dt=torch.long)
            self.visited=alloc(4,dt=torch.long)
            self.ts=alloc(2,dt=torch.long)
            self.samples=alloc(5,128,dt=torch.long)
            self.x=alloc(1,40,132)
            self.n=alloc(1,40,132)
            self.images=alloc(2,256,256,3,dt=torch.uint8)
            self.raw=alloc(8,dt=torch.float32)
            self.state=alloc(1,1,132)
            self.pix=alloc(512,1536)
            self.y=alloc(1,16,7,dt=torch.double)
            self.history=alloc(4,1,40,132) if debug else None
            def host(t):
                return torch.empty_like(t,device='cpu',pin_memory=True)
            self.himage=host(self.images)
            self.hraw=host(self.raw)
            self.hnoise=host(self.n)
            self.hout=host(self.x if original else self.y)
            self.im=self.himage.numpy()
            self.rs=self.hraw.numpy()
            self.out=self.hout.numpy() if not original else None
            self.b=make(m,self.a,self.step,variant)
            self._capture()

    def _tag(self,name):
        if self.trace:
            nodes=LIB.count(stream())
            self.segments[self.part].append([name,nodes])
            if self.profile:
                i=len(self.marks[self.part])
                self.marks[self.part].append(name)
                native('mark',self.samples,i+(128 if self.part=='body' else 0),self.step if self.part=='body' else None,128)

    def _startup(self,launch):
        m,b=self.model,self.b
        self._tag('KI')
        if not self.original:
            native('ki',self.images,m.xy,m.lut,self.pix)
        self._tag('KS')
        if not self.original:
            native('ks',self.raw,m.bounds['state'],self.state)
        native('init_req',self.n,self.x,self.step,self.t)
        self._tag('KVp')
        native('mark',self.ts,0,None,0)
        x=b.KVp(self.pix)
        deep=[]
        for i in range(len(m.v.blocks)):
            self._tag('KV.'+str(i))
            x,feature=b.KV(i,x)
            if feature is not None:deep.append(feature)
        self._tag('KVm')
        x=b.KVm(x)
        for i in range(len(m.l.layers)):
            self._tag('KT.'+str(i))
            x=b.KT(i,x,deep)
        self.backbone=x
        self._tag('KP')
        self.vl,self.st,self.strength=b.KP(x,self.state)
        if launch:native('start_loop',self.handle)

    def _body(self,single):
        b=self.b
        self._tag('KE')
        h,temb=b.KE(self.x,self.t,self.st)
        for i in range(len(self.model.h.model.transformer_blocks)):
            self._tag('KA.'+str(i))
            h=b.KA(i,h,temb,self.vl)
            self._tag('KF.'+str(i))
            h=b.KF(i,h)
        self._tag('KO')
        v=b.KO(h,temb)
        self._tag('KU')
        z=b.KU(self.x,v,self.strength)
        native('update',z,self.x,self.step,self.history,self.t,self.visited)
        self._tag('KD')
        if not single:native('finish',self.x,self.step,self.t,None if self.original else self.model.bounds['action'],self.y,self.ts,int(single))

    def _record(self,part,fn):
        self.part=part
        self.segments[part]=[]
        self.marks[part]=[]
        self.trace=True
        g=torch.cuda.CUDAGraph(keep_graph=True)
        self.s.synchronize()
        g.capture_begin()
        try:
            fn()
        finally:
            g.capture_end()
            self.trace=False
        code=LIB.kernel_nodes(ct.c_void_p(g.raw_cuda_graph()))
        if code:raise RuntimeError(f"kernel-only conversion failed {code}")
        info=(ct.c_int*16)()
        assert LIB.inspect(ct.c_void_p(g.raw_cuda_graph()),info)==0
        self.audit[part]=list(info)
        assert list(info)[1:3]==[1,1] and not any(list(info)[3:]),list(info)
        return g

    def _capture(self):
        self.handle=torch.zeros(1,dtype=torch.int64,device='cuda')
        for _ in range(3):
            self._startup(False)
            self._body(True)
        self.s.synchronize()
        self.start=self._record('startup',lambda:self._startup(True))
        self.body=self._record('body',lambda:self._body(False))
        native('instantiate',ct.c_void_p(self.body.raw_cuda_graph()),ct.byref(self.exec))
        self.handle.fill_(self.exec.value)
        self.start.instantiate()
        self.s.synchronize()
        self.start.replay()
        self.s.synchronize()

    @torch.inference_mode()
    def teacher(self,states):
        assert self.debug and len(states)==4
        preds=[]
        with torch.cuda.stream(self.s):
            self.s.wait_stream(torch.cuda.current_stream())
            for k,prev in enumerate(states):
                self.step.fill_(k)
                self.t.fill_(k*250)
                self.x.copy_(prev)
                self._body(True)
                preds.append(self.x.clone())
            result=torch.stack(preds)
        torch.cuda.current_stream().wait_stream(self.s)
        return result

    def _pack(self,obs,noise):
        if LANG in obs and obs[LANG]!=[self.prompt]:raise ValueError('prompt changed')
        if noise.device.type!='cpu' or noise.dtype!=BF or noise.shape!=(1,40,132):
            raise ValueError('expected CPU BF16 [1,40,132]')
        for i,k in enumerate(VIEWS):
            a=obs['video.'+k]
            if a.shape!=(1,1,256,256,3) or a.dtype!=np.uint8:raise ValueError(k)
            self.im[i]=a[0,0]
        for i,k in enumerate(KEYS):
            v=obs['state.'+k]
            if v.shape!=(1,1,1+(i==6)) or v.dtype!=np.float32:raise ValueError(k)
            self.rs[i:i+v.size]=v[0,0]
        self.hnoise.copy_(noise)

    @torch.inference_mode()
    def infer(self,observation,initial_noise):
        if not self.exec.value:raise RuntimeError('runtime closed')
        with torch.cuda.stream(self.s):
            if self.original:
                f=self.model.p.process_observation({**observation,LANG:[self.prompt]},TAG)
                self.pix.copy_(f.pixel_values.bfloat16(),non_blocking=True)
                self.state.copy_(f.state.bfloat16(),non_blocking=True)
                self.hnoise.copy_(initial_noise)
            else:
                self._pack(observation,initial_noise)
                self.images.copy_(self.himage,non_blocking=True)
                self.raw.copy_(self.hraw,non_blocking=True)
            self.n.copy_(self.hnoise,non_blocking=True)
            self.start.replay()
            self.launches+=1
            self.hout.copy_(self.x if self.original else self.y,non_blocking=True)
            self.s.synchronize()
        if self.original:
            return self.model.p.decode_action(self.hout.float().numpy(),TAG)
        return {k:self.out[:,:,i:i+1].copy() for i,k in enumerate(KEYS)}

    def model_ms(self):
        # Read only after infer has synchronized the graph and its tail children.
        b,e=self.ts.tolist()
        assert e>b>0
        return (e-b)*1e-6

    def close(self):
        if self.exec.value:
            self.s.synchronize()
            if LIB.release(self.exec): raise RuntimeError('release')
            self.exec=ct.c_void_p()
            self.start.reset()
            self.body.reset()
            for k in list(vars(self)):
                if k not in ('exec','audit','segments','marks','launches'):delattr(self,k)
