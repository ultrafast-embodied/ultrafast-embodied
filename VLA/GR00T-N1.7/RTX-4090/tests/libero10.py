"""Closed loop LIBERO-10 evaluation. Rendering and physics are outside model timing."""
import os,sys,math,random,argparse,json,time
from pathlib import Path
import numpy as np
import torch
work=Path(os.environ['WORK'])
sys.path.insert(0,os.environ.get('LIBERO_REPO',str(work/'sim')))
sys.path.append(os.environ.get('LIBERO_EXTRA',str(Path(os.environ['ASSETS']).parent/'sim/deps')))
data=Path(os.environ.get('LIBERO_DATA',str(Path(os.environ['ASSETS']).parent/'sim/LIBERO/libero/libero')))
os.environ.update(MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',NUMBA_CACHE_DIR=str(work/'cache/numba'),LIBERO_CONFIG_PATH=str(work/'libero_cfg'))
(work/'libero_cfg').mkdir(exist_ok=True)
cfg={'benchmark_root':str(data),'bddl_files':str(data/'bddl_files'),'assets':str(data/'assets'),'init_states':str(data/'init_files'),'datasets':os.environ['ASSETS']}
assert all(Path(p).exists() for p in cfg.values())
(work/'libero_cfg/config.yaml').write_text(json.dumps(cfg))
from libero.libero import benchmark
from libero.libero.envs import OffScreenRenderEnv

def unpack(raw,prompt,obs_from_arrays):
    # Both views and state come from the very same env.step().
    images=np.stack([raw[k][::-1,::-1,:] for k in ('agentview_image','robot0_eye_in_hand_image')])
    q=raw['robot0_eef_quat']
    w=float(np.clip(q[3],-1,1))
    d=math.sqrt(1-w*w)
    axis=2.*q[:3]*math.acos(w)/d if d>0 else np.zeros(3)
    vec=np.concatenate([raw['robot0_eef_pos'],axis,raw['robot0_gripper_qpos']]).astype(np.float32)
    return obs_from_arrays(images,vec,prompt)

@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--variant',required=True)
    ap.add_argument('--tasks',type=int,nargs='+',default=list(range(10)))
    ap.add_argument('--episodes',type=int,default=1)
    ap.add_argument('--first',type=int,default=0)
    ap.add_argument('--max-steps',type=int,default=520)
    ap.add_argument('--chunk',type=int,default=8)
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args()
    assert 1<=a.chunk<=16 and a.episodes>0 and a.first>=0
    torch.set_num_threads(1)
    if a.variant == 'gr00t_official':
        from original_gr00t import FIELDS as KEYS, observation as obs_from_arrays, load_policy
        DEFAULT_SEED = 20261212
        def make_policy(prompt):
            return load_policy(os.environ['CHECKPOINT'])
    elif a.variant in ('5090_best','5090_eager'):
        from libero_policy import DEFAULT_SEED, KEYS, fixed_noise, obs_from_arrays, policy
        def make_policy(prompt):
            return policy(a.variant,os.environ['CHECKPOINT'],prompt)
    else:
        from model import DEFAULT_SEED, KEYS, fixed_noise, obs_from_arrays, Model
        from runtime import Runtime
        m=Model(os.environ['CHECKPOINT'])
        def make_policy(prompt):
            return Runtime(m.path,(256,256),prompt,model=m,variant=a.variant)
    if a.variant != 'gr00t_official':
        n=fixed_noise()
    suite=benchmark.get_benchmark('libero_10')()
    records=[]
    for i in a.tasks:
        task=suite.get_task(i)
        states_file=data/'init_files'/task.problem_folder/task.init_states_file
        # Only the public LIBERO initial-state array is loaded here.
        states=torch.load(states_file,map_location='cpu',weights_only=False)
        assert len(states)>=a.first+a.episodes
        prompt=task.language
        rt=make_policy(prompt)
        env=OffScreenRenderEnv(bddl_file_name=suite.get_task_bddl_file_path(i),camera_heights=256,camera_widths=256,ignore_done=True)
        try:
            for j in range(a.first,a.first+a.episodes):
                seed=DEFAULT_SEED+100*i+j
                random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
                env.seed(seed);env.reset()
                raw=env.set_init_state(states[j])
                for _ in range(10):raw,_,_,_=env.step([0.]*6+[-1.])
                done=False;steps=0;calls=0
                while steps<a.max_steps and not done:
                    obs=unpack(raw,prompt,obs_from_arrays)
                    pred=rt.get_action(obs)[0] if a.variant == 'gr00t_official' else rt.infer(obs,n)
                    calls+=1
                    chunk=np.concatenate([pred[k] for k in KEYS],-1)[0].astype(np.float32)
                    assert chunk.shape==(16,7) and np.isfinite(chunk).all()
                    chunk[:,-1]=-np.sign(2*chunk[:,-1]-1)
                    for action in chunk[:min(a.chunk,a.max_steps-steps)]:
                        raw,reward,_,info=env.step(action.tolist())
                        steps+=1
                        done=bool(env.check_success())
                        if done:break
                row=dict(task=i,episode=j,prompt=prompt,seed=seed,success=done,steps=steps,calls=calls)
                print('rollout',row,flush=True)
                records.append(row)
                a.out.write_text(json.dumps(dict(variant=a.variant,chunk=a.chunk,max_steps=a.max_steps,episodes=records,
                      successes=sum(x['success'] for x in records),queue=os.getenv('GPU_PROFILE_QUEUE_JOB','direct')),indent=2))
        finally:
            if a.variant != 'gr00t_official':
                rt.close()
            env.close()
if __name__=='__main__':main()
