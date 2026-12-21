"""Replaceable compute blocks; scheduler lives in runtime.py."""
import numpy as np
import torch


class Blocks:
    from engine.prepost import KI, KS, KD
    from engine.vision.patch import patch as KVp
    from engine.vision.assembly import KVm

    def prepare_constants(self):
        from engine.weights import prepare_recipe

        prepare_recipe(self)
        import cv2

        # Derive separable area-resize weights from the supplied OpenCV implementation.
        w = cv2.resize(np.eye(243, dtype=np.float32), (243, 256), interpolation=cv2.INTER_AREA)
        idx = np.argsort(-w, axis=1)[:, :2]
        weights = np.take_along_axis(w, idx, axis=1)
        self.ri = torch.tensor(idx, device="cuda")
        self.rw = torch.tensor(np.rint(weights * 2048), dtype=torch.int64, device="cuda")
        self.smin = torch.tensor(
            np.concatenate([self.params["state"][k]["min"] for k in self.keys]), device="cuda"
        )
        self.smax = torch.tensor(
            np.concatenate([self.params["state"][k]["max"] for k in self.keys]), device="cuda"
        )
        self.svalid = ~torch.isclose(self.smin, self.smax, rtol=1e-5, atol=1e-8)
        self.amin = torch.tensor(
            np.concatenate([self.params["action"][k]["min"] for k in self.mod["action"].modality_keys]),
            device="cuda",
        )
        self.amax = torch.tensor(
            np.concatenate([self.params["action"][k]["max"] for k in self.mod["action"].modality_keys]),
            device="cuda",
        )
        grid = self.fixed["image_grid_thw"]
        self.vpos = self.v.fast_pos_embed_interpolate(grid)
        rope = self.v.rot_pos_emb(grid).reshape(512, -1)
        emb = torch.cat((rope, rope), -1)
        self.vrope = (emb.cos(), emb.sin())
        self.cu = torch.tensor(
            [0, 256, 512], dtype=torch.int32
        )  # static metadata on CPU; no per-request D2H
        ids = self.fixed["input_ids"]
        self.imask = ids == self.model.backbone.model.config.image_token_id
        self.image_indices = self.imask[0].nonzero().flatten()
        if self.image_indices.numel() != 128:
            raise ValueError("Expected 128 visual tokens")
        self.emb = self.l.embed_tokens(ids)
        self.deepstack_map = torch.full((ids.shape[1],), -1, device="cuda", dtype=torch.int32)
        self.deepstack_map[self.image_indices] = torch.arange(
            self.image_indices.numel(), device="cuda", dtype=torch.int32
        )
        pos, _ = self.model.backbone.model.model.get_rope_index(
            ids, grid, attention_mask=self.fixed["attention_mask"]
        )
        self.pos = pos
        self.cachepos = torch.arange(ids.shape[1], device="cuda")
        self.trope = self.l.rotary_emb(self.emb, pos)
        self.causal = torch.triu(
            torch.full(
                (ids.shape[1], ids.shape[1]), float("-inf"), device="cuda", dtype=torch.bfloat16
            ),
            1,
        )[None, None]
        self.posids = torch.arange(40, device="cuda")
        self.eid = self.fixed["embodiment_id"]
        self.nonimg = ~self.imask
        self.img = self.imask
        text_indices = self.nonimg[0].nonzero().flatten().to(torch.int32)
        vision_indices = self.img[0].nonzero().flatten().to(torch.int32)
        self.qdit.attention_indices = {
            j: (
                text_indices
                if j % (2 * self.a.model.attend_text_every_n_blocks) == 0
                else vision_indices
            )
            for j in range(0, 32, 2)
        }
        self.vel_strength = torch.ones_like(self.noise)
        assert not self.a.config.strict_action_padding_mask and not self.a.config.strict_vl_padding_mask
        from engine.setup import prepare

        prepare(self)

    def KV(self, j, h):
        self.mark(f"KV{j}")
        h = self.v.blocks[j](h, cu_seqlens=self.cu, position_embeddings=self.vrope)
        deep = None
        if j in self.v.deepstack_visual_indexes:
            if not torch.cuda.is_current_stream_capturing():
                return h, self.v.deepstack_merger_list[self.v.deepstack_visual_indexes.index(j)](h)
            # This branch is read only and first consumed by the language model.
            self._deep_inputs.append(h)
            self._deep_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self._deep_stream):
                deep = self.v.deepstack_merger_list[self.v.deepstack_visual_indexes.index(j)](h)
        return h, deep

    def KT(self, j, h, deep):
        self.mark(f"KT{j}")
        h = self.l.layers[j](
            h,
            attention_mask=None,
            position_ids=self.pos[0],
            cache_position=self.cachepos,
            position_embeddings=self.trope,
            deepstack=deep,
            token_map=self.deepstack_map,
        )
        return h

    def KP(self, h, state):
        self.mark("KP")
        self.vl = self.a.vl_self_attention(self.a.vlln(h.half())).bfloat16()
        self.qdit.prepare_kv(self.vl)

    def KA(self, j, h, temb):
        self.mark(f"KA{j}")
        mask = (
            None
            if j % 2
            else (self.nonimg if j % (2 * self.a.model.attend_text_every_n_blocks) == 0 else self.img)
        )
        return self.qdit.attention(j, h, temb, mask)

    def KF(self, j, h):
        self.mark(f"KF{j}")
        return self.qdit.feedforward(j, h)
