# Copyright 2026 The RUAInfer Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Molmo2 BF16 GPU loop including proposal verification and image encoding."""

from __future__ import annotations

import numpy as np

from .fused import residual_norm, rotary_norm, swiglu
from .graphs import Engine, inference


class Grounder(Engine):
    """One Molmo2 worker. No text or result cache."""

    @inference
    def __init__(self, checkpoint, library, prompt, device=6):
        import torch
        from PIL import Image
        from transformers import AutoModelForImageTextToText, AutoProcessor

        context = 1024
        self.processor = AutoProcessor.from_pretrained(
            checkpoint, trust_remote_code=False, local_files_only=True
        )
        self.processor.image_processor.max_crops = 6
        self.tok = self.processor.tokenizer
        self.model = (
            AutoModelForImageTextToText.from_pretrained(
                checkpoint,
                trust_remote_code=False,
                local_files_only=True,
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
            )
            .eval()
            .to(device)
        )
        self.text = self.model.model.language_model
        self.blank = Image.new
        stops = np.zeros(152064, dtype=np.uint8)
        for token, i in self.tok.get_vocab().items():
            if any(
                stop in token for stop in ('">', "'>", "</points>", "</point>", "/>")
            ):
                stops[i] = 1
        super().__init__(
            1, library, context, 28, stops, (151645, 151643), first_device=device
        )
        r = self.ranks[0]
        torch.cuda.synchronize(device)
        with r.active():
            self.kv = torch.zeros(
                36, 2, context + 8, 8, 128, dtype=torch.bfloat16, device=device
            )
            self.rope = self.text.rotary_emb(self.kv, r.steps[None, :])
            for width in (8, 2, 1):
                r.capture(width, lambda: self._decode(r, width), width)

        layout = self._layout(512, 512, prompt)
        self.length = len(layout[0])
        self.prepare(
            "grounder", lambda r: self._arena(r, 512, 512, layout), self._prefill
        )

    def _layout(self, height, width, prompt):
        from transformers.models.molmo2.image_processing_molmo2 import (
            compute_crop_geometry,
        )

        text = self.processor.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": [{"type": "text", "text": prompt}, {"type": "image"}],
                }
            ],
            add_generation_prompt=True,
            tokenize=False,
        )
        # Static image topology is determined once on a dummy, never on user RGB.
        inp = self.processor(
            text=text, images=[self.blank("RGB", (width, height))], return_tensors="pt"
        )
        shape = compute_crop_geometry(
            height,
            width,
            max_crops=self.processor.image_processor.max_crops,
            overlap_margins=[4, 4],
            crop_size=378,
            patch_size=14,
        )
        ids = inp.input_ids[0].int().numpy()
        patch = np.flatnonzero(ids == 151938)
        return (
            ids,
            patch,
            inp.image_token_pooling.long(),
            inp.mm_token_type_ids[0].bool(),
            shape,
        )

    def _arena(self, r, h, w, layout):
        import torch

        ids, patch, pool, mm, shape = layout
        with r.active():
            device = r.device
            indices = pool.to(device)
            valid = indices >= 0
            if not valid.any(-1).all().item():
                raise ValueError("Empty image token")
            self.end = int(mm.sum()) + 1
            if mm[0] or not mm[1 : self.end].all():
                raise ValueError(
                    "Expected contiguous image tokens immediately after BOS"
                )
            size = h * w * 3
            buf = torch.zeros(size, dtype=torch.uint8, device=device)
            return {
                "staging": torch.empty(128 + size, dtype=torch.uint8, pin_memory=True),
                "input": buf,
                "tokens": torch.from_numpy(ids).to(device),
                "rgb": buf.view(h, w, 3),
                "patch": torch.from_numpy(patch).to(device),
                "indices": indices.clamp_min(0),
                "valid": valid,
                "denom": valid.float()
                .sum(1)
                .clamp_min(1)
                .to(torch.bfloat16)[:, None, None],
                "shape": shape,
            }

    def _vision(self, a):
        import torch
        from torch.nn import functional as F

        if hasattr(self, "_pack_crops"):
            x = self._pack_crops(a)
        else:
            image = a["rgb"].permute(2, 0, 1)[None].float().contiguous()

            def resize(h, w):
                x = (
                    F.interpolate(image, (h, w), mode="bilinear", align_corners=False)
                    .round()
                    .clamp_(0, 255)
                )
                return (x - 127.5) / 127.5

            _, _, h, w = a["shape"]
            crops = (
                resize(h, w)
                .unfold(2, 378, 266)
                .unfold(3, 378, 266)
                .permute(0, 2, 3, 1, 4, 5)
                .reshape(-1, 3, 378, 378)
            )
            x = torch.cat((resize(378, 378), crops)).permute(0, 2, 3, 1)
            x = x.reshape(-1, 27, 14, 27, 14, 3).transpose(2, 3).reshape(-1, 729, 588)
        model = self.model.model
        vision = model.vision_tower
        hidden = (
            vision.patch_embedding(x.to(torch.bfloat16))
            + vision.positional_embedding[None]
        )
        outputs = {}
        layers = model.config.adapter_config.vision_feature_layer
        for i, layer in enumerate(vision.layers):
            hidden = layer(hidden, None)
            if i in layers:
                outputs[i] = hidden
            if i == max(layers):
                break
        if hasattr(self, "_pool_patches"):
            patches = self._pool_patches(a,layers,outputs)
        else:
            features = torch.cat([outputs[j] for j in layers], -1)
            patches = features.flatten(0, 1)[a["indices"]] * a["valid"].unsqueeze(-1)
        query = patches.sum(1, keepdim=True) / a["denom"]
        proj = model.multi_modal_projector
        values, _ = proj.image_pooling_2d(
            query, patches, attention_mask=a["valid"][:, None, None, :]
        )
        return proj.image_projector(values.squeeze(1))

    def _prefill(self, r, a):
        ids = a["tokens"]
        values = a["features"] if "features" in a else self._vision(a)
        x = self.text.embed_tokens(ids)
        x.index_add_(0, a["patch"], values)
        r.mark(24)
        pred = self._forward(x, r.steps[: ids.numel()], True, a.get("last"))
        r.mark(25)
        return pred

    def _image_prefix(self, r, arena, features):
        end = self.end
        x = self.text.embed_tokens(arena["tokens"][:end])
        x.index_add_(0, arena["patch"], features)
        self._forward(x, r.steps[:end], True)

    def _text_suffix(self, r, arena):
        ids = arena["tokens"]
        x = self.text.embed_tokens(ids[self.end :])
        return self._forward(
            x, r.steps[self.end : len(ids)], False, r.state[2:3] - self.end
        )

    def _decode(self, r, width):
        ids = r.state[16 : 16 + width]
        positions = r.steps[:width] + r.state[6:7]
        return self._forward(self.text.embed_tokens(ids), positions, False)

    def _forward(self, x, pos, prefill, last=None):
        from torch.nn import functional as F

        from .molmo_attention import attend

        n = x.shape[0]
        r = self.ranks[0]
        rope = tuple(v.index_select(1, pos) for v in self.rope)
        # The split changes GEMM selection. Keep the K/V and MLP down
        # projections in the same reduction regime as the 939-row graph
        # on A800. Padded rows never enter attention or persistent KV.
        rows = n
        if prefill and n == self.end:
            rows = 800
        elif not prefill and last is not None:
            rows = 544

        def pad(t):
            return F.pad(t, (0, 0, 0, rows - n)) if rows > n else t

        x, norm = residual_norm(r, x, self.text.layers[0].input_layernorm.weight)
        for idx, layer in enumerate(self.text.layers):
            att = layer.self_attn
            cache = self.kv[idx]
            kv_in = pad(norm)
            q, k = rotary_norm(
                r,
                att.q_proj(norm),
                att.k_proj(kv_in)[:n],
                att.q_norm.weight,
                att.k_norm.weight,
                rope,
                cache=cache,
                value=att.v_proj(kv_in)[:n].view(n, 8, 128),
                slots=None if prefill else pos,
            )
            k, v = cache[:, : n if prefill else self.context].unbind()
            if prefill:
                import torch

                end = self.end
                bos = v[:1].repeat_interleave(4, dim=1)
                image = F.scaled_dot_product_attention(
                    q[:, :, 1:end],
                    k[:end].transpose(0, 1)[None],
                    v[:end].transpose(0, 1)[None],
                    enable_gqa=True,
                )[0].transpose(0, 1)
                if n == end:
                    y = torch.cat((bos, image), dim=0)
                else:
                    suffix = attend(q[0, :, end:].transpose(0, 1), k, v, pos[end:])
                    y = torch.cat((bos, image, suffix), dim=0)
            else:
                y = attend(q[0].transpose(0, 1), k, v, pos)
            out = att.o_proj(y.view(n, -1))
            x, norm = residual_norm(r, out, layer.post_attention_layernorm.weight, x)
            mlp = layer.mlp
            down = mlp.down_proj(
                pad(swiglu(r, mlp.gate_proj(norm), mlp.up_proj(norm)))
            )[:n]
            if idx + 1 < len(self.text.layers):
                x, norm = residual_norm(
                    r, down, self.text.layers[idx + 1].input_layernorm.weight, x
                )
            else:
                x = x + down
        if prefill and n == self.end:
            return None
        if prefill or last is not None:
            x = x[-1:] if last is None else x.index_select(0, last - 1)
        return self.model.lm_head(self.text.norm(x)).argmax(-1)

    @inference
    def generate(self, image, *, host=False):
        """Locate one point in a fresh RGB frame."""
        if image.shape != (512, 512, 3) or image.dtype != np.uint8:
            raise ValueError("Expected 512x512 RGB8")
        with self.lock:
            self.roots["grounder"][0]["staging"].numpy()[128:].reshape(image.shape)[
                :
            ] = image
            self.last_tokens = self.run("grounder", self.length, 28, True, host)
            return self.tok.decode(self.last_tokens)
