"""Load the LIBERO-10 shards and prepare only fixed prompt/grid metadata."""
import os,json,ctypes as ct
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from safetensors import safe_open
from transformers import Qwen3VLConfig,Qwen3VLForConditionalGeneration
from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7Config,Gr00tN1d7ActionHead
from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor,EmbodimentTag
from gr00t.model.modules.qwen3_backbone import Qwen3Backbone
BF=torch.bfloat16
TAG=EmbodimentTag.LIBERO_PANDA
KEYS=('x','y','z','roll','pitch','yaw','gripper')
VIEWS=('image','wrist_image')
LANG='annotation.human.action.task_description'
DEFAULT_SEED=20261212
LIB=ct.CDLL(os.path.join(os.environ['WORK'],'build','libgraph.so'))

def arg(x):
    return ct.c_void_p(x.data_ptr()) if isinstance(x,torch.Tensor) else x

def stream():
    return ct.c_void_p(torch.cuda.current_stream().cuda_stream)

def native(name,*args):
    status=getattr(LIB,name)(stream(),*map(arg,args))
    if status: raise RuntimeError(f'{name}: CUDA {status}')

def obs_from_arrays(images,state,prompt):
    assert images.shape==(2,256,256,3) and images.dtype==np.uint8
    assert state.shape==(8,) and state.dtype==np.float32
    return {**{'video.'+k:images[i][None,None] for i,k in enumerate(VIEWS)},
            **{'state.'+k:state[i:i+(1 if i<6 else 2)][None,None] for i,k in enumerate(KEYS)},LANG:[prompt]}

def read_frame(file):
    with np.load(file,allow_pickle=False) as f:
        return obs_from_arrays(f['images'],f['state'],str(f['prompt']))

def fixed_noise(seed=DEFAULT_SEED):
    return torch.randn((1,40,132),generator=torch.Generator().manual_seed(seed),dtype=BF)

def gpu(x):
    return x.to(device='cuda',dtype=BF if x.is_floating_point() else x.dtype)

def load_weights(path,model):
    index=json.loads((path/'model.safetensors.index.json').read_text())['weight_map']
    state={}
    for filename in sorted(set(index.values())):
        with safe_open(str(path/filename),framework='pt',device='cpu') as f:
            for k in f.keys():
                assert index[k]==filename
                state[k]=gpu(f.get_tensor(k))
    assert len(state)==len(index)
    model.load_state_dict(state,assign=True,strict=True)
    return len(state)

class Model(torch.nn.Module):
    def __init__(self,checkpoint):
        super().__init__()
        path=Path(checkpoint)
        self.path=path.resolve()
        cosmos=os.environ['COSMOS']
        config=self.config=Gr00tN1d7Config.from_pretrained(str(path))
        assert (config.action_horizon,config.max_action_dim,config.max_state_dim,config.num_inference_timesteps,config.num_timestep_buckets,config.select_layer)==(40,132,132,4,1000,16)
        assert not config.strict_action_padding_mask and config.use_alternate_vl_dit
        q=Qwen3VLConfig.from_pretrained(cosmos)
        q.text_config.num_hidden_layers=config.select_layer
        q.text_config.use_cache=False
        q._attn_implementation='flash_attention_2'
        q.text_config._attn_implementation=q.vision_config._attn_implementation='flash_attention_2'
        self.backbone=Qwen3Backbone.__new__(Qwen3Backbone)
        torch.nn.Module.__init__(self.backbone)
        self.backbone.tune_llm=self.backbone.tune_visual=False
        self.backbone.select_layer=config.select_layer
        with torch.device('meta'):
            self.backbone.model=Qwen3VLForConditionalGeneration(q)
            self.action_head=Gr00tN1d7ActionHead(config)
        self.weights_loaded=load_weights(path,self)
        self.backbone._reset_rotary_inv_freq()
        self.backbone._apply_vision_patch_embed_channels_last()
        self.eval().requires_grad_(False)
        self.p=Gr00tN1d7Processor.from_pretrained(path,model_name=cosmos)
        self.p.eval()
        self.p.validate_strict_action_padding_mask(config)
        cfg=self.p.modality_configs[TAG.value]
        assert tuple(cfg['video'].modality_keys)==VIEWS and list(cfg['video'].delta_indices)==[0]
        assert tuple(cfg['state'].modality_keys)==tuple(cfg['action'].modality_keys)==KEYS
        assert len(cfg['action'].delta_indices)==16 and self.p.embodiment_id_mapping[TAG.value]==2
        assert self.p.shortest_image_edge==256 and self.p.crop_fraction==.95
        assert len(self.v.blocks)==24 and len(self.l.layers)==16 and len(self.h.model.transformer_blocks)==32
        assert all(x.is_cuda for x in self.parameters())
        self.bounds={}
        for kind,n in [('state',8),('action',7)]:
            stats=self.p.state_action_processor.norm_params[TAG.value][kind]
            a=np.concatenate([stats[k][b] for b in ('min','max') for k in KEYS])
            assert len(a)==2*n and np.all(a[n:]>a[:n])
            self.bounds[kind]=torch.tensor(a,dtype=torch.float64,device='cuda')
        i=np.arange(256)
        src=i*243//256
        f=np.maximum(i+1-(src+1)*(256/243),0).astype(np.float32)
        self.xy=torch.tensor(np.stack([src+6,np.rint(f*2048)],-1),device='cuda',dtype=torch.int32)
        self.lut=((torch.arange(256).float()-127.5)/127.5).to('cuda',BF)
        self.cat=torch.tensor([2],device='cuda',dtype=torch.int32)
        self.pos=torch.arange(40,device='cuda')
    @property
    def v(self):return self.backbone.model.model.visual
    @property
    def l(self):return self.backbone.model.model.language_model
    @property
    def h(self):return self.action_head

    def prepare(self,prompt):
        m=self.backbone.model.model
        obs=obs_from_arrays(np.zeros((2,256,256,3),np.uint8),np.zeros(8,np.float32),prompt)
        f=self.p.process_observation(obs,TAG)
        grid=f.image_grid_thw.cuda()
        assert grid.tolist()==[[1,16,16],[1,16,16]]
        ids=f.input_ids.cuda()
        mask=ids==m.config.image_token_id
        ix=mask[0].nonzero().flatten()
        assert len(ix)==128 and f.attention_mask.all()
        pos,_=m.get_rope_index(ids,grid,attention_mask=f.attention_mask.cuda())
        pe=self.v.fast_pos_embed_interpolate(grid)
        rot=self.v.rot_pos_emb(grid).reshape(512,-1)
        rot=torch.cat([rot,rot],-1)
        tok=self.l.embed_tokens(ids)
        return SimpleNamespace(prompt=prompt,ids=ids,grid=grid,mask=mask,ix=ix,text=(~mask[0]).nonzero().flatten(),
            tok=tok,pe=pe,vr=(rot.cos(),rot.sin()),cu=torch.tensor([0,256,512],dtype=torch.int32,device='cuda'),
            tr=self.l.rotary_emb(tok,pos),pos=pos,seq=ids.shape[-1],tc=torch.tensor([0,ids.shape[-1]],device='cuda',dtype=torch.int32))
