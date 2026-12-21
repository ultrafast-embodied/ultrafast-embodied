"""Reference operator partition. Fixed shapes eliminate host shape queries."""
import torch
import torch.nn.functional as F
from flash_attn import flash_attn_varlen_func
from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb_vision

class Blocks:
    def __init__(self,m,a,step,variant):
        self.m,self.a,self.step,self.variant=m,a,step,variant
        self.h=m.h
        self.d=m.h.model

    def KVp(self,pix):
        return self.m.v.patch_embed(pix)+self.a.pe

    def KV(self,i,x):
        v=self.m.v
        b=v.blocks[i]
        a=b.attn
        q,k,w=a.qkv(b.norm1(x)).view(512,3,16,64).unbind(1)
        q,k=apply_rotary_pos_emb_vision(q,k,*self.a.vr)
        cu=self.a.cu
        y=flash_attn_varlen_func(q,k,w,cu,cu,256,256,softmax_scale=a.scaling)
        x=x+a.proj(y.reshape(512,-1))
        x=x+b.mlp(b.norm2(x))
        deep=None
        if i in v.deepstack_visual_indexes:
            deep=v.deepstack_merger_list[v.deepstack_visual_indexes.index(i)](x)
        return x,deep

    def KVm(self,x):
        return self.a.tok.index_copy(1,self.a.ix,self.m.v.merger(x).unsqueeze(0))

    def KT(self,i,x,deep):
        x=self.m.l.layers[i](x,attention_mask=None,position_embeddings=self.a.tr,cu_seq_lens_q=self.a.tc,cu_seq_lens_k=self.a.tc,max_length_q=self.a.seq,max_length_k=self.a.seq)
        if i<len(deep):
            x.index_copy_(1,self.a.ix,x.index_select(1,self.a.ix)+deep[i][None])
        return x

    def KP(self,x,state):
        h=self.h
        vl=h.vl_self_attention(h.vlln(x))
        return vl,h.state_encoder(state,self.m.cat),torch.ones((1,40,132),device=x.device,dtype=x.dtype)

    def KE(self,actions,t,state):
        f=self.h.action_encoder(actions,t,self.m.cat)
        f=f+self.h.position_embedding(self.m.pos)[None]
        return torch.cat((state,f),1),self.d.timestep_encoder(t)

    def KA(self,i,x,temb,vl):
        b=self.d.transformer_blocks[i]
        y=b.norm1(x,temb)
        enc=mask=None
        if i%2==0:
            enc=vl
            mask=~self.a.mask if i%(2*self.d.attend_text_every_n_blocks)==0 else self.a.mask
        return b.attn1(y,encoder_hidden_states=enc,attention_mask=mask)+x

    def KF(self,i,x):
        b=self.d.transformer_blocks[i]
        return b.ff(b.norm3(x))+x

    def KO(self,x,temb):
        shift,scale=self.d.proj_out_1(F.silu(temb)).chunk(2,dim=1)
        x=self.d.norm_out(x)*(1+scale[:,None])+shift[:,None]
        return self.h.action_decoder(self.d.proj_out_2(x),self.m.cat)[:,-40:]

    def KU(self,actions,v,strength):
        return actions+0.25*v*strength
