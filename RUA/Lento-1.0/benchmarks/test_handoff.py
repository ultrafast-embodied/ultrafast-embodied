"""Small equivalence and stale-frame tests for the isolated handoff runtime."""
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import sys
import numpy as np
if not __debug__:raise RuntimeError('Assertions required')

def client():
    from robots.libero.env_client import LiberoEnvClient, BaseEnvClient
    from robots.libero.lento.motion import _initial_pose, move_pose_lento, move_delta_lento
    from rpent.stateless import gap_frames
    from rpent.inference.clients import GrounderClient
    from gap_cache import FramePairs
    from concurrent.futures import ThreadPoolExecutor
    from threading import get_ident
    class Mock:
        reads=0
        value=0
        def call(self,method,**kwargs):
            assert method=='env.raw_obs'
            self.reads+=1
            return dict(robot0_eef_pos=np.array([float(self.value),.0,.0]),
                        robot0_eef_quat=np.array([0.,0.,0.,1.]),
                        robot0_gripper_qpos=np.array([0.01,-0.01]))
    mock=Mock()
    e=object.__new__(LiberoEnvClient)
    e._client=mock
    e._pose_epoch=0
    e._pose_boundary=None
    e.return_all_frames=False
    e.terminated=e.truncated=False
    p=NS(env=e)
    for name in ('step','chunk_step','reset'):
        mock.reads=0
        raw=e.boundary_raw()
        for k,v in raw.items():
            obs=_initial_pose(p)[k]
            assert obs.dtype==v.dtype and v.tobytes()==obs.tobytes()
            obs.fill(4)
            assert _initial_pose(p)[k].tobytes()==v.tobytes()
        assert mock.reads==1
        def advance(*args,**kwargs):
            assert e._pose_boundary is None
            mock.value+=1
            return ({},{}) if name=='reset' else ({},.0,False,False,{})
        with patch.object(BaseEnvClient,name,advance):
            e.reset() if name=='reset' else getattr(e,name)([0.]*7)
        assert _initial_pose(p)['robot0_eef_pos'][0]==mock.value and mock.reads==2
    e.boundary_raw()
    hits=mock.reads
    with ThreadPoolExecutor(max_workers=1) as t:t.submit(e.measured_pose).result()
    assert mock.reads==hits+1
    e.terminated=True
    e.measured_pose()
    assert mock.reads==hits+2
    e.terminated=False
    e.boundary_raw()
    with patch.object(BaseEnvClient,'step',side_effect=RuntimeError):
        try:e.step([0.]*7)
        except RuntimeError:pass
        else:raise AssertionError
    assert e._pose_boundary is None
    print('Pose arrays bit-exact, defensive copies, reset/step/chunk/exception/thread/terminal checks passed')
    # Exercise the actual control path both with and without the boundary state.
    for pose_args in [dict(target_yaw=0.3),dict(quaternion_xyzw=[0.,0.,0.,1.]),None]:
        def run(cached):
            actions=[]
            mock.value=0
            if cached:e.boundary_raw()
            else:e._discard_pose()
            def step(a):
                actions.append(a.copy())
                e._discard_pose()
                mock.value+=0.01
            p._step_env=step
            if pose_args is None:
                move_delta_lento(p,[.05,0,0],max_steps=2)
            else:
                move_pose_lento(p,[.05,0,0],max_steps=2,**pose_args)
            assert actions
            return np.asarray(actions)
        np.testing.assert_array_equal(run(False),run(True))
    print('Identical actions for orientation, quaternion and relative movement')
    imgs=[np.full((512,512,3),v,np.uint8) for v in (7,13)]
    for rgb in imgs:rgb.flags.writeable=False
    frames=[NS(rgb=v,camera=k,observation_id='first') for k,v in zip(gap_frames._CAMERAS,imgs)]
    pairs=FramePairs()
    token=pairs.publish('test','first',frames)
    gap_frames._RECENT['first']=(token,(b'a',b'b'),imgs)
    class TestRPC:
        base_url='http://127.0.0.1:28320'
        def call(self,method,*,kwargs,timeout_s):
            assert method=='grounder.ground'
            self.last=kwargs
            if 'frame_ref' in kwargs:
                image=pairs.ground_image(kwargs['frame_ref'])
                assert 'image' not in kwargs and image is expected
            else:
                np.testing.assert_array_equal(expected,kwargs['image'])
            return dict(found=True,point_xy=[123,256],extra={'image_size':[512,512]})
    ground=object.__new__(GrounderClient)
    ground._transport=TestRPC()
    ground._default_point_mode='surface'
    ground._timeout_s=60.
    for expected in imgs:
        saved=ground.ground(expected,'cup')
        assert 'frame_ref' in ground._transport.last
        ref=ground._transport.last['frame_ref']
        inline=ground.ground(expected.copy(),'cup')
        assert 'image' in ground._transport.last
        assert saved.point_xy==inline.point_xy and saved.image_size==inline.image_size==(512,512)
    ground.ground(expected,'cup',point_mode='native')
    assert 'image' in ground._transport.last
    ground._transport.base_url='http://127.0.0.1:9999'
    ground.ground(expected,'cup')
    assert 'image' in ground._transport.last
    pairs.publish('other','first',frames)
    try:pairs.ground_image(ref)
    except ValueError:pass
    else:raise AssertionError
    print('Grounder camera, transport, alternate endpoint and expired-pair checks passed')

def views():
    import torch
    import ast
    from collections import OrderedDict
    cls=next(s for s in ast.parse(Path('runtime/engine/models.py').read_text()).body if isinstance(s,ast.ClassDef) and s.name=='EncoderCache')
    scope=dict(torch=torch,np=np,OrderedDict=OrderedDict)
    exec(compile(ast.Module(body=[cls],type_ignores=[]),'models.py','exec'),scope)
    enc=object.__new__(scope['EncoderCache'])
    enc.frame=torch.zeros((8,8,3),dtype=torch.uint8)
    enc.output=torch.empty((2,3))
    enc.cache=OrderedDict()
    enc.rank=NS(launch=lambda _:enc.output.copy_(enc.frame[0,:2]))
    for order in ([3,5,3,7],[3,5,1,9],list(range(15)),[4,8,6,4]):
        pics=[np.full((8,8,3),n,np.uint8) for n in order]
        ready=enc.prepare_views(pics, overlap=True)
        dst=torch.empty((len(order)*2,3))
        hits=enc.gather(pics,dst,ready)
        assert hits==ready[1]
        assert torch.equal(dst,torch.tensor(order).repeat_interleave(2)[:,None].expand_as(dst))
    print('Early vision results, duplicate views and eviction retained exact ordering')

if __name__=='__main__':
    {'client':client,'views':views}[sys.argv[1]]()
