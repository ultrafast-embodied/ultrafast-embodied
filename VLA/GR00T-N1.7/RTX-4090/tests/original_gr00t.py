"""Original Isaac policy with fixed-shape capture bindings for Transformers' host shape queries."""
from contextlib import ExitStack
from unittest.mock import patch

import numpy as np
import torch
from transformers import modeling_flash_attention_utils as flash
from transformers.models.qwen3_vl import modeling_qwen3_vl as qwen
from gr00t.data.types import MessageType
from gr00t.policy.gr00t_policy import Gr00tPolicy, _rec_to_dtype

FIELDS = ("x", "y", "z", "roll", "pitch", "yaw", "gripper")
LANG = "annotation.human.action.task_description"


def load_policy(checkpoint):
    return Gr00tPolicy("LIBERO_PANDA", str(checkpoint), device="cuda:0")


def observation(images, state, prompt):
    video = {key: img.reshape(1, 1, 256, 256, 3)
             for key, img in zip(("image", "wrist_image"), images, strict=True)}
    fields = {key: state[i:i + (2 if i == 6 else 1)].reshape(1, 1, -1)
              for i, key in enumerate(FIELDS)}
    return {"video": video, "state": fields, "language": {LANG: [[prompt]]}}


def preprocess(policy, obs):
    data = policy._to_vla_step_data(policy._unbatch_observation(obs)[0])
    sample = policy.processor([{"type": MessageType.EPISODE_STEP.value, "content": data}])
    return _rec_to_dtype(policy.collate_fn([sample]), torch.bfloat16)["inputs"]


def decode(policy, actions, obs):
    arr = actions.float().cpu().numpy()
    return {key: value.astype(np.float32) for key, value in
            policy.processor.decode_action(arr, policy.embodiment_tag, obs["state"]).items()}


class Baseline:
    @torch.inference_mode()
    def __init__(self, policy, prompt):
        self.policy = policy
        self.prompt = prompt
        dummy = observation(np.zeros((2,256,256,3),np.uint8),np.zeros(8,np.float32),prompt)
        self.payload = {k:v.cuda() for k,v in preprocess(policy,dummy).items()}
        self.noise = torch.zeros((1,40,132),dtype=torch.bfloat16,device="cuda")
        q = policy.model.backbone.model
        self.q = q
        p = self.payload
        self.grid = p["image_grid_thw"].cpu()
        self.mask = p["input_ids"].eq(q.config.image_token_id)
        self.indices = self.mask[0].nonzero().flatten()
        self.rope = q.model.get_rope_index(p["input_ids"],p["image_grid_thw"],attention_mask=p["attention_mask"])
        self.cu = torch.tensor([0,p["input_ids"].numel()],dtype=torch.int32,device="cuda")
        self.vis_cu = torch.tensor([0,256,512],dtype=torch.int32,device="cuda")
        # The original interpolator builds its bilinear indices/coefficients on the CPU.
        coords = torch.linspace(0,q.visual.num_grid_per_side-1,16)
        floor = coords.int()
        ceil = (floor+1).clamp(max=q.visual.num_grid_per_side-1)
        frac = coords-floor
        self.pi = torch.stack([(u[:,None]*q.visual.num_grid_per_side+v).flatten().repeat(2)
                               for u in (floor,ceil) for v in (floor,ceil)]).long().cuda()
        self.pw = torch.stack([(u[:,None]*v).flatten().repeat(2)
                               for u in (1-frac,frac) for v in (1-frac,frac)]).to(q.visual.dtype).cuda()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with self._bindings(), torch.cuda.stream(s):
            for _ in range(3):
                self._compute()
            s.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph,stream=s):
                self.action = self._compute()
        torch.cuda.synchronize()

    def _vision(self,pixels,grid):
        v = self.q.visual
        y = v.patch_embed(pixels)
        p = v.pos_embed(self.pi)*self.pw[:,:,None]
        p = p[0]+p[1]+p[2]+p[3]
        p = p.view(2,8,2,8,2,-1).permute(0,1,3,2,4,5).reshape(512,-1)
        y = y+p
        rotary = v.rot_pos_emb(self.grid).reshape(512,-1)
        r = torch.cat((rotary,rotary),-1)
        pos = r.cos(),r.sin()
        deep = []
        for i,block in enumerate(v.blocks):
            y = block(y,cu_seqlens=self.vis_cu,position_embeddings=pos)
            if i in v.deepstack_visual_indexes:
                deep.append(v.deepstack_merger_list[v.deepstack_visual_indexes.index(i)](y))
        return v.merger(y).split((64,64)),deep

    def _bindings(self):
        stack = ExitStack()
        bind = lambda obj,key,fn: stack.enter_context(patch.object(obj,key,fn))
        q=self.q
        bind(q.model,"get_image_features",self._vision)
        bind(q.model,"get_rope_index",lambda *a,**k:self.rope)
        bind(q.model,"get_placeholder_mask",
             lambda ids,inputs_embeds,**kw: ((ids==q.config.image_token_id).unsqueeze(-1).expand_as(inputs_embeds),None))
        bind(q.language_model,"_deepstack_process",lambda x,mask,values:
             x.index_copy_(1,self.indices,x.index_select(1,self.indices).clone()+values.unsqueeze(0)))
        bind(qwen,"create_causal_mask",lambda **kw:None)
        bind(flash,"_is_packed_sequence",lambda position_ids,batch_size:position_ids is not None)
        bind(flash,"_prepare_from_posids",lambda q,k,v,pos: (q.reshape(-1,*q.shape[-2:]),k.reshape(-1,*k.shape[-2:]),
                 v.reshape(-1,*v.shape[-2:]),(self.cu,self.cu),(pos.numel(),pos.numel())))
        registry = qwen.ALL_ATTENTION_FUNCTIONS
        fn = registry["flash_attention_2"]
        def fixed_max(module,q,k,v,attention_mask,**kwargs):
            if kwargs.get("cu_seq_lens_q") is not None:
                kwargs.update(max_length_q=256,max_length_k=256)
            return fn(module,q,k,v,attention_mask,**kwargs)
        stack.enter_context(patch.dict(registry._global_mapping,{"flash_attention_2":fixed_max}))
        stack.enter_context(patch("torch.randn",return_value=self.noise))
        return stack

    def _compute(self):
        return self.policy.model.get_action(self.payload)["action_pred"]

    @torch.inference_mode()
    def _stage(self, obs, noise):
        cpu = preprocess(self.policy,obs)
        for k,v in cpu.items():
            self.payload[k].copy_(v)
        self.noise.copy_(noise)

    def replay(self):
        self.graph.replay()

    @torch.inference_mode()
    def infer(self,obs,noise):
        self._stage(obs,noise)
        self.replay()
        return decode(self.policy,self.action,obs)

    def close(self):
        self.graph.reset()
