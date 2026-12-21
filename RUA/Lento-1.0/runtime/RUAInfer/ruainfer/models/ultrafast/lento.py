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

"""Fixed-view Lento TP8. Only batch-one BF16 greedy generation.

Projection packing and sharding follow vLLM's Qwen3_5Model, Qwen3NextAttention
and QwenGatedDeltaNetAttention (Apache-2.0, vLLM contributors). No model
runner, paged cache, distributed executor or scheduler is required.
"""

from __future__ import annotations

import ctypes
import json
import threading
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .fused import GDN_BLOCK, exchange_norm, residual_norm, rotary_norm, swiglu
from .graphs import Engine, inference, ptr


_capture_lock = threading.RLock()


@contextmanager
def _stable_gemm():
    """Keep BF16 partial sums out of Qwen projections across suffix sizes.

    This flag is process-wide. Only set it while warming or recording the
    graph. Replays already use the captured kernels, even on other threads.
    """
    import torch

    with _capture_lock:
        matmul = torch.backends.cuda.matmul
        previous = matmul.allow_bf16_reduced_precision_reduction
        split_k = matmul.allow_bf16_reduced_precision_reduction_split_k
        if previous:
            matmul.allow_bf16_reduced_precision_reduction = (False, split_k)
        try:
            yield
        finally:
            if previous:
                matmul.allow_bf16_reduced_precision_reduction = (previous, split_k)


def _layer(weights, index, rank, context):
    """Partition one decoder block before uploading it to each GPU."""
    import torch

    prefix = f"model.language_model.layers.{index}."

    def get(name):
        return weights[prefix + name]

    def shard(x, axis=0):
        return x.chunk(8, axis)[rank]

    def qkv(x):
        return torch.cat([shard(v) for v in x.split([2048, 2048, 6144])])

    def upload(x):
        return x.contiguous().to(device=rank, dtype=torch.bfloat16)

    def rows(name):
        return shard(get(name + ".weight"))

    def scale(name):
        return get(name + ".weight").float().add(1).to(rank)

    l = SimpleNamespace(
        before=scale("input_layernorm"),
        after=scale("post_attention_layernorm"),
        up=upload(torch.cat([rows("mlp.gate_proj"), rows("mlp.up_proj")])),
        down=upload(shard(get("mlp.down_proj.weight"), 1)),
    )
    if index % 4 == 3:
        # Three query heads per GPU. Every pair shares one KV head.
        kv = [
            get("self_attn." + p + "_proj.weight").chunk(4)[rank // 2]
            for p in ("k", "v")
        ]
        l.projection = upload(torch.cat([rows("self_attn.q_proj"), *kv]))
        l.q = scale("self_attn.q_norm")
        l.k = scale("self_attn.k_norm")
        l.output = upload(shard(get("self_attn.o_proj.weight"), 1))
        l.cache = torch.zeros(2, context, 1, 256, device=rank, dtype=torch.bfloat16)
    else:
        l.projection = upload(
            torch.cat(
                [
                    qkv(get("linear_attn.in_proj_qkv.weight")),
                    *(rows("linear_attn.in_proj_" + p) for p in ("z", "b", "a")),
                ]
            )
        )
        l.kernel = qkv(get("linear_attn.conv1d.weight")).squeeze(1).float().to(rank)
        # Preserve the prefill rounding independently of decode. FLA applies
        # exp to the original log parameter inside its recurrent kernel.
        a_log = shard(get("linear_attn.A_log")).float()
        l.A = -a_log.exp().to(rank)
        l.A_log = a_log.to(rank)
        l.bias = shard(get("linear_attn.dt_bias")).float().to(rank)
        l.norm = upload(get("linear_attn.norm.weight"))
        l.output = upload(shard(get("linear_attn.out_proj.weight"), 1))
        l.history = torch.zeros(3, 1280, device=rank, dtype=torch.bfloat16)
        l.memory = torch.zeros(6, 128, 128, device=rank, dtype=torch.float)
    return l


def _rms(x, scale):
    import torch

    y = x.float()
    return (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1.0e-6) * scale).to(
        torch.bfloat16
    )


def _gate_norm(r, x, w, z, pipeline=None):
    import torch

    if not (
        x.shape[1:] == (6, 128)
        and x.is_contiguous()
        and z.shape == (len(x), 768)
        and w.is_contiguous()
        and z.stride() == (2112 if pipeline and pipeline.stride else 2060, 1)
        and w.shape == (128,)
        and x.dtype == w.dtype == z.dtype == torch.bfloat16
    ):
        raise ValueError("Unexpected GDN output layout")
    out = torch.empty_like(x)
    gate = pipeline.stride.gate2112 if pipeline and pipeline.stride else r.lib.gdn_norm
    r.check(gate(ptr(x), ptr(w), ptr(z), ptr(out), len(x), r.handle))
    return out


def _target_linear(x, weight):
    """Keep the existing K=7 verifier geometry for both decode schedules.

    The 1-row GEMV and the 8-row GEMM use different reduction orders on
    A800. Pad only independent projection rows. No padded row is ever
    passed to the attention, recurrent state or commit logic.
    """
    return _project(x, weight, 8 if len(x) == 1 else 0)


def _project(x, weight, rows):
    """Keep the original GEMM geometry for shape-sensitive BF16 reductions.

    A different M can select a different split-K algorithm. Padding only
    these projections preserves the full prompt reduction order on A800.
    The recurrent, MLP and collective paths still process only real rows.
    """
    from torch.nn import functional as F

    if not rows:
        return F.linear(x, weight)
    return F.linear(F.pad(x, (0, 0, 0, rows - len(x))), weight)[: len(x)]


def _delta(r, l, x, prefill, verify=False, rows=0, rolling=None, pipeline=None):
    import torch
    from torch.nn import functional as F

    n = x.shape[0]
    if rolling is not None:
        slot = rolling["slot"]
        l.history.copy_(l.hist_bank.index_select(0, slot)[0])
        l.memory.copy_(l.mem_bank.index_select(0, slot)[0])
    project = pipeline.project if pipeline else _project
    proj = project(x, l.projection, rows)
    packed, z, b, a = proj[:, :2060].split([1280, 768, 6, 6], dim=-1)
    mixed = torch.empty_like(packed, memory_format=torch.contiguous_format)
    decay = torch.empty(n, 6, dtype=torch.float32, device=x.device)
    beta = torch.empty_like(decay)
    if verify:
        r.check(
            r.lib.prepare_verify_fp32(
                ptr(proj),
                ptr(l.kernel),
                ptr(l.A),
                ptr(l.bias),
                ptr(l.history_slots),
                ptr(r.state),
                ptr(mixed),
                ptr(decay),
                ptr(beta),
                r.handle,
            )
        )
    else:
        inv = torch.empty(n, 4, dtype=torch.float32, device=x.device)
        conv = pipeline.stride.conv2112 if pipeline and pipeline.stride else r.lib.prepare_prefill_fp32
        r.check(
            conv(
                ptr(proj),
                ptr(l.kernel),
                ptr(l.A),
                ptr(l.bias),
                None if prefill else ptr(l.history),
                ptr(mixed),
                ptr(decay),
                ptr(beta),
                ptr(inv),
                n,
                r.handle,
            )
        )
        if rolling is not None:
            # The convolution carries three *real* inputs, not padding.
            hist = packed.index_select(0, rolling["gather"]).view(-1, 3, 1280)
            l.hist_bank.index_copy_(0, rolling["save"], hist[:-1])
            l.history.copy_(hist[-1])
        elif n >= 3:
            l.history.copy_(packed[-3:])
        elif prefill:
            l.history.copy_(F.pad(packed, (0, 0, 3 - n, 0)))
        else:
            l.history.copy_(torch.cat((l.history[n:], packed)))
    y = torch.empty(n, 6, 128, device=x.device, dtype=torch.bfloat16)
    if verify or (n == 1 and not prefill):
        from .gdn_decode import recurrent

        recurrent(
            mixed, proj, l.A_log, l.bias,
            l.memory_slots if verify else l.memory,
            r.state if verify else None,
            y,
        )
    elif rolling is not None:
        if pipeline:
            rolling_delta = pipeline.rolling_delta
        else:
            from .gdn_prefill import rolling_delta

        rolling_delta(inv, mixed, proj, l.A_log, l.bias, l.memory, y, rolling, l.mem_bank)
    elif n >= GDN_BLOCK:
        from .chunk import chunk_delta

        chunk_delta(
            inv,
            mixed,
            decay,
            beta,
            l.memory,
            y,
            prefill,
        )
    else:
        r.check(
            r.lib.scan_delta_fp32(
                ptr(inv),
                ptr(mixed),
                ptr(decay),
                ptr(beta),
                ptr(l.memory),
                ptr(y),
                n,
                int(prefill),
                r.handle,
            )
        )
    output = pipeline.output if pipeline else _target_linear
    return output(_gate_norm(r, y, l.norm, z, pipeline).flatten(1), l.output)


def _text_attention(r, kernel, q, k, v, used):
    """Single contiguous sequence with a device-side right edge and optional left pad."""
    import torch

    query = q[0].transpose(0, 1)
    n = len(query)
    if not (
        query.shape == (n, 3, 256)
        and k.shape == v.shape == (r.context, 1, 256)
        and q.dtype == k.dtype == v.dtype == torch.bfloat16
        and used.shape == (1,)
        and used.dtype == torch.int32
        and all(t.is_contiguous() and t.device == q.device for t in (query, k, v, used))
    ):
        raise ValueError("Invalid Qwen TP8 attention layout")
    out = torch.empty_like(query)
    lse = q.new_empty((3, n), dtype=torch.float32)
    pad = ptr(r.left_pad) if hasattr(r, "left_pad") else None
    r.check(
        kernel(
            ptr(query), ptr(k), ptr(v), ptr(out), ptr(lse), ptr(used),
            pad, n, r.context, r.handle,
        )
    )
    return out.transpose(0, 1)[None]


def _attention(r, l, x, positions, rope, used, kernel, start=0, rows=0, cu=None, pipeline=None):
    from torch.nn import functional as F

    n = x.shape[0]
    project = pipeline.project if pipeline else _project
    qg, k, v = project(x, l.projection, rows).split([1536, 256, 256], dim=-1)
    gate = qg.view(n, 3, 512)[:, :, 256:]
    cache = l.cache if used is not None else l.cache[:, start : start + n]
    q, k = rotary_norm(
        r,
        qg,
        k,
        l.q,
        l.k,
        rope,
        cache=cache,
        value=v.view(n, 1, 256),
        slots=positions if used is not None else None,
    )
    v = cache[1]
    if used is not None:
        y = _text_attention(r, kernel, q, k, v, used)
    elif cu is not None:
        # A separate causal sequence isolates the zero-filled left padding.
        import torch

        y = torch.ops.aten._flash_attention_forward(
            q[0].transpose(0, 1), k, v, cu, cu, n, n, 0.0, True, False
        )[0].transpose(0, 1)[None]
    else:
        if start:
            k, v = l.cache[:, : start + n].unbind()
            # Align SDPA's causal triangle with the cached columns.
            q = F.pad(q, (0, 0, start, 0))
        elif rows:
            # Prime with the full causal triangle. The right padding is
            # invisible to real queries and never enters the persistent KV.
            pad = (0, 0, 0, rows - n)
            q, k, v = (
                F.pad(q, pad),
                F.pad(k, (0, 0, 0, 0, 0, rows - n)),
                F.pad(v, (0, 0, 0, 0, 0, rows - n)),
            )
        y = F.scaled_dot_product_attention(
            q,
            k.transpose(0, 1)[None],
            v.transpose(0, 1)[None],
            is_causal=True,
            enable_gqa=True,
        )
    # Match the compiled Qwen sigmoid * attention fusion. Keep the gate
    # in FP32 until after multiplication, including speculative rows.
    values = y[0, :, start : start + n].transpose(0, 1)
    gated = (values * gate.float().sigmoid()).to(values.dtype)
    output = pipeline.output if pipeline else _target_linear
    return output(gated.reshape(n, -1), l.output)


def _positions(patch, context, grid_side=16):
    """Construct interleaved M-RoPE positions, continuing through decode."""
    import torch

    pos = torch.arange(context).repeat(3, 1)
    tokens = grid_side**2
    offsets = torch.arange(tokens)
    if patch.numel() % tokens:
        raise ValueError("Incomplete camera grid")
    for block in patch.view(-1, tokens):
        start = int(block[0])
        if not torch.equal(block, start + offsets):
            raise ValueError(f"Each camera must occupy {tokens} contiguous patches")
        end = start + tokens
        base = int(pos[0, start])
        pos[:, start:end] = base
        pos[1, start:end] += offsets // grid_side
        pos[2, start:end] += offsets % grid_side
        # Text continues one position after the last spatial coordinate.
        pos[:, end:] -= tokens - grid_side
    return pos


class _TextRotary:
    """Build the Qwen interleaved M-RoPE table once in CUDA FP32."""

    def __init__(self, config, context):
        import torch

        params = config.rope_parameters
        if not params["mrope_interleaved"] or params["mrope_section"] != [11, 11, 10]:
            raise ValueError("Expected Lento's 64-dimensional interleaved M-RoPE")
        dims = torch.arange(0, 64, 2, device=0, dtype=torch.float32)
        inv = 1.0 / (params["rope_theta"] ** (dims / 64))
        angles = torch.arange(context, device=0, dtype=torch.float32)[:, None] * inv
        # Position IDs are assembled on the host before staging on all TP ranks.
        self.table = torch.stack((angles.cos(), angles.sin())).bfloat16().cpu()

    def __call__(self, positions):
        import torch

        # T,H,W repeat until the final T,H pair (11 + 11 + 10).
        indices = positions.T.repeat(1, 11)[:, :32]
        half = self.table.gather(1, indices[None].expand(2, -1, -1))
        return torch.cat((half, half), dim=-1).unsqueeze(1)


class Lento(Engine):
    """Shared Planner and Observer with static TP8 decoder and shared ViT."""

    @inference
    def __init__(
        self,
        checkpoint,
        library,
        prompts,
        *,
        context=512,
        capacity=24,
        draft=None,
        variable=False,
    ):
        import torch
        from safetensors import safe_open
        from transformers import AutoConfig, AutoProcessor
        from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

        if (
            context < 1
            or context > (65535 if variable else 4096)
            or capacity < 2
            or capacity % 2
            or capacity >= context
        ):
            raise ValueError(
                "Expected an even token cap below the supported context length"
            )
        super().__init__(8, library, context, capacity, [0], (248046, 248044))
        path = Path(checkpoint)
        cfg = AutoConfig.from_pretrained(path, local_files_only=True)
        processor = AutoProcessor.from_pretrained(path, local_files_only=True)
        self.tok = processor.tokenizer
        files = json.loads((path / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        weights = {}
        for name in sorted(set(files.values())):
            with safe_open(path / name, framework="pt", device="cpu") as f:
                weights.update({k: f.get_tensor(k) for k in f.keys()})
        cfg.vision_config._attn_implementation = "sdpa"
        # Load visual weights before constructing the fixed-grid position tables.
        self.vision = qwen.Qwen3_5VisionModel(cfg.vision_config)
        self.vision.load_state_dict(
            {
                k.removeprefix("model.visual."): v
                for k, v in weights.items()
                if k.startswith("model.visual.")
            },
            assign=True,
        )
        self.vision.eval().to(0, dtype=torch.bfloat16)
        self.embed = weights["model.language_model.embed_tokens.weight"].to(
            0, dtype=torch.bfloat16
        )
        self.rotary = _TextRotary(cfg.text_config, context)
        self.fa = ctypes.CDLL(str(Path(library).resolve().with_name("qwen_fa.so")))
        self._setup_vision(512)
        torch.cuda.synchronize(0)
        for r in self.ranks:
            with r.active():
                d = r.device
                r.layers = [_layer(weights, i, d, self.context) for i in range(64)]
                r.norm = (weights["model.language_model.norm.weight"].float() + 1).to(d)
                r.head = (
                    weights["lm_head.weight"].chunk(8)[d].to(d, dtype=torch.bfloat16)
                )
                r.rope = torch.zeros(
                    2, 1, self.context, 64, dtype=torch.bfloat16, device=d
                )
        del weights
        if variable:
            for r in self.ranks:
                with r.active():
                    r.left_pad = torch.zeros(1, dtype=torch.int32, device=r.device)
        self.speculative = draft is not None
        if self.speculative:
            from .draft import Draft

            with safe_open(
                Path(draft) / "model.safetensors", framework="pt", device="cpu"
            ) as f:
                w = {k: f.get_tensor(k) for k in f.keys()}
            for r in self.ranks:
                with r.active():
                    for l in r.layers:
                        if hasattr(l, "memory"):
                            for name in ("memory", "history"):
                                slots = torch.zeros(
                                    (9, *getattr(l, name).shape),
                                    dtype=getattr(l, name).dtype,
                                    device=r.device,
                                )
                                setattr(l, name + "_slots", slots)
                                setattr(l, name, slots[0])
                    r.draft = Draft(r, w)
            del w
            for r in self.ranks:
                r.capture(8, lambda: self._forward(r, None, True), 8)
        for r in self.ranks:
            r.capture(1, lambda: self._forward(r, None), 1)
        self.processor = processor
        self.image_id = cfg.image_token_id
        self.parallel_planner = False
        self.peer_vision = None
        self.prompts = {}
        self.views = {}
        self.epoch = 0
        self.reference_valid = False
        for role, prompt in prompts.items():
            self.compile_prompt(role, prompt)

    @inference
    def compile_prompt(self, role, messages):
        """Compile fixed camera slots, including interleaved labels and system text."""
        import torch
        from PIL import Image

        with self.lock:
            if role in self.roots:
                raise ValueError("Duplicate prompt key")
            if isinstance(messages, str):
                messages = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image"},
                            {"type": "text", "text": messages},
                        ],
                    }
                ]
            count = sum(
                1
                for m in messages
                if isinstance(m["content"], list)
                for item in m["content"]
                if item["type"] == "image"
            )
            if count not in (1, 2, 4):
                raise ValueError("Expected 1, 2 or 4 ordered camera views")
            text = self.processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=False,
                enable_thinking=False,
            )
            inp = self.processor(
                text=text,
                images=[Image.new("RGB", (512, 512)) for _ in range(count)],
                return_tensors="pt",
            )
            ids = inp.input_ids[0]
            patch = torch.where(ids == self.image_id)[0]
            if len(ids) + self.capacity > self.context or patch.numel() != 256 * count:
                raise ValueError(
                    f"Unexpected grid or too many tokens: {len(ids)} + {self.capacity}"
                )
            pos = _positions(patch, self.context)
            rope = self.rotary(pos)
            self.prepare(
                role, lambda r: self._arena(r, ids, patch, rope, count), self._forward
            )
            self.prompts[role] = ids.tolist()
            self.views[role] = count

    @inference
    def cache_text(self, role, block=128):
        """Prime a role-specific state through the text before its first view."""
        with self.lock:
            arenas = self.roots[role]
            if block < 1:
                raise ValueError("Invalid prefix alignment")
            # Replaying a suffix must start a fresh WY block, as in the full prompt.
            from math import lcm

            block = lcm(block, GDN_BLOCK)
            if role == "planner":
                self.reference_valid = False
            end = int(arenas[0]["patch"][0].item()) // block * block
            key = (role, "suffix")
            if key in self.roots or end < 1:
                raise ValueError("Missing or already primed text prefix")

            def setup(r):
                base = arenas[r.device]
                return {
                    "staging": base["staging"],
                    "rope": base["rope"],
                    "ids": base["ids"][:end],
                    "rows": len(base["ids"]),
                }

            temp = (role, "text")
            self.prepare(temp, setup, self._forward)
            self.run(temp, end, 1)
            for r in self.ranks:
                r.release(temp)
            del self.roots[temp]

            def make(r):
                with r.active():
                    base = arenas[r.device]
                    a = dict(
                        base, ids=base["ids"][end:], start=end, rows=len(base["ids"])
                    )
                    if r.device == 0:
                        a["patch"] = base["patch"] - end
                    # Every mutable prefix tensor must be copied out of the
                    # shared decoder pool before warming the next root.
                    a["restore"] = [(t, t.clone()) for t in self._state_views(r, end)]
                    return a

            self.prepare(key, make, self._forward)
            return end

    def _state_views(self, r, n):
        for l in r.layers:
            if hasattr(l, "cache"):
                yield l.cache[:, :n]
            else:
                yield l.history
                yield l.memory
        if self.speculative:
            yield r.draft.cache[:, :, :n]

    def _setup_vision(self, image_side):
        import torch
        from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

        v = self.vision
        if image_side not in (320, 512):
            raise ValueError("Expected 320px Observer or 512px Planner input")
        self.image_side = image_side
        patches = image_side // 16
        self.grid = torch.tensor([[1, patches, patches]])
        self.grid_side = patches // v.spatial_merge_size
        self.image_tokens = self.grid_side**2
        weight = v.pos_embed.weight
        ids = qwen.get_vision_position_ids(self.grid, v.spatial_merge_size, kwargs={})
        ids = ids.to(weight.device)
        # Same corner order and BF16 fused multiply-add rounding as the
        # Qwen3-VL Triton interpolator. Compute once per role before capture.
        side = v.num_grid_per_side
        y, x = (ids.float() * ((side - 1) / (patches - 1))).unbind(1)
        top, left = y.long(), x.long()
        bottom = (top + 1).clamp(max=side - 1)
        right = (left + 1).clamp(max=side - 1)
        dy, dx = y - top, x - left
        br = dy * dx
        tr = dx - br
        self.pos = weight.new_zeros((len(ids), weight.shape[1]))
        for row, col, coeff in (
            (top, left, 1 - dy - tr),
            (top, right, tr),
            (bottom, left, dy - br),
            (bottom, right, br),
        ):
            self.pos.addcmul_(weight[row * side + col], coeff[:, None].to(weight.dtype))

        # Module.to(bfloat16) also rounds nonpersistent inverse frequencies.
        # Rebuild them from config and round only the final cos/sin tables.
        rotary = qwen.Qwen3_5VisionRotaryEmbedding(v.config)
        self.rot = tuple(t.to(weight.dtype) for t in rotary(self.pos, ids))

    @_stable_gemm()
    def _vision(self, rgb, peer=False):
        import torch
        from transformers.models.qwen3_5.modeling_qwen3_5 import (
            apply_rotary_pos_emb_vision,
        )

        if rgb.shape != (self.image_side, self.image_side, 3):
            raise ValueError("Image size disagrees with the captured vision grid")
        side = self.grid_side
        rows = self.image_tokens * 4
        x = (rgb.float() - 127.5) / 127.5
        x = x.view(side, 2, 16, side, 2, 16, 3).permute(0, 3, 1, 4, 6, 2, 5)
        x = x.unsqueeze(-3).expand(-1, -1, -1, -1, -1, 2, -1, -1).reshape(rows, 1536)
        v, pos, rot = self.peer_vision if peer else (self.vision, self.pos, self.rot)
        # Patches are already flattened in C,T,H,W order. Qwen's non-overlapping
        # Conv3d uses a linear projection on this stack, including fused bias.
        proj = v.patch_embed.proj
        x = torch.nn.functional.linear(
            x.to(torch.bfloat16), proj.weight.flatten(1), proj.bias
        ) + pos

        # Same stream as the capturing rank. Reuse the output and LSE scratch
        # after each projection, independently on both camera GPUs.
        r = self.ranks[rgb.device.index]
        ctx = torch.empty_like(x)
        lse = x.new_empty((16, rows), dtype=torch.float32)
        for block in v.blocks:
            qkv = block.attn.qkv(block.norm1(x)).view(rows, 3, 16, 72)
            q, k, value = qkv.unbind(1)
            q, k = apply_rotary_pos_emb_vision(q, k, *rot)
            q, k = q.contiguous(), k.contiguous()
            r.check(
                self.fa.vision_fa_forward(
                    ptr(q), ptr(k), ptr(value),
                    ptr(ctx), ptr(lse), value.stride(0), rows, r.handle,
                )
            )
            x = x + block.attn.proj(ctx)
            x = x + block.mlp(block.norm2(x))
        return v.merger(x)

    @staticmethod
    def _arena(r, ids, patch, rope, count):
        import torch

        size = count * 512 * 512 * 3 if r.device == 0 else 0
        with r.active():
            a = {
                "staging": torch.empty(128 + size, dtype=torch.uint8, pin_memory=True),
                "ids": ids.to(r.device),
                "rope": rope.to(r.device),
            }
            if size and count == 2:
                a["saved"] = torch.zeros(2, 256, 5120, device=0, dtype=torch.bfloat16)
            if size:
                a.update(
                    input=torch.zeros(count, 512, 512, 3, dtype=torch.uint8, device=0),
                    patch=patch.to(0),
                )
            return a

    @_stable_gemm()
    def _forward(self, r, arena, verify=False, *, pipeline=None):
        import torch
        from torch.nn import functional as F

        prefill = arena is not None
        from .draft import TAPS, vocab

        taps = []
        ids = arena["ids"] if prefill else r.state[16 : 24 if verify else 17]
        n = len(ids)
        rolling = arena if prefill and "slot" in arena else None
        start = arena.get("start", 0) if prefill else 0
        single = not prefill and not verify
        rows = arena.get("rows", 0) if prefill else (8 if single else 0)
        if prefill:
            for dest, src in arena.get("restore", ()):
                dest.copy_(src)
            r.rope.copy_(arena["rope"])
            positions = r.steps[start : start + n]
            if rolling is not None:
                positions = positions + rolling["slot"] * rolling["block"]
            used = rolling["cu"][1][1:] if rolling is not None else None
        else:
            positions = r.steps[:n] + r.state[6:7]
            if verify:
                r.draft.propose(r, self.embed, positions)
            # Include the whole speculative block. Bottom-right causal
            # alignment hides later draft rows from every earlier query.
            used = r.state[6:7] + n
        rope = r.rope.index_select(2, positions).unbind()
        if r.device == 0:
            x = F.embedding(ids, self.embed)
            if prefill and "cu" in arena and rolling is None:
                x.masked_fill_((positions < r.left_pad)[:, None], 0)
            if prefill and "encoded_views" in arena:
                x.index_copy_(0, arena["patch"], arena["encoded_views"])
            elif prefill and "input" in arena:
                first = 0
                if "reference" in arena:
                    x.index_copy_(
                        0, arena["patch"][:512], arena["reference"].flatten(0, 1)
                    )
                    first = 2
                for i, view in enumerate(arena["input"].unbind(), first):
                    visual = self._vision(view)
                    if "saved" in arena:
                        arena["saved"][i].copy_(visual)
                    x.index_copy_(0, arena["patch"][256 * i : 256 * (i + 1)], visual)
        else:
            x = torch.empty(n, 5120, device=r.device, dtype=torch.bfloat16)
        if prefill and "parallel_views" in arena:
            # Fixed two-view adaptation of vLLM vision.run_dp_sharded_vision_model.
            # Only rank zero consumes the wrist embedding before TP broadcast.
            wrist = (
                self._vision(arena["input"][0], peer=True) if r.device == 1 else x[:256]
            )
            wrist = r.exchange(wrist, 3)
            if r.device == 0:
                if "saved" in arena:
                    arena["saved"][1].copy_(wrist)
                x.index_copy_(0, arena["patch"][-256:], wrist)
        if prefill:
            r.mark(24)
        x = pipeline.broadcast(r, x) if pipeline else r.exchange(x, 1)
        x, u = residual_norm(r, x, r.layers[0].before)
        for i, l in enumerate(r.layers):
            a = (
                _attention(
                    r,
                    l,
                    u,
                    positions,
                    rope,
                    used,
                    pipeline.text_fa if pipeline and pipeline.text_fa else self.fa.text_fa,
                    start,
                    rows,
                    arena.get("cu") if prefill else None,
                    pipeline,
                )
                if i % 4 == 3
                else _delta(
                    r,
                    l,
                    u,
                    prefill and not start and rolling is None,
                    verify,
                    rows,
                    rolling,
                    pipeline,
                )
            )
            if pipeline and i + 1 < len(r.layers):
                # Interleave the output projection, MLP and TP reductions.
                x, u = pipeline.block(r, l, a, x, r.layers[i + 1])
            else:
                x, u = exchange_norm(r, a, l.after, x)
                gate, up = F.linear(u, l.up).chunk(2, -1)
                down = F.linear(swiglu(r, gate, up, single_round=True), l.down)
                if i + 1 < len(r.layers):
                    x, u = exchange_norm(r, down, r.layers[i + 1].before, x)
                else:
                    # The final GemmaRMSNorm also consumes the FP32 sum.
                    # Select only rows that feed the LM head before upcasting.
                    delta = r.exchange(down)
                    if rolling is not None:
                        idx = rolling["last"] - 1
                        x, delta = x.index_select(0, idx), delta.index_select(0, idx)
                    elif not verify:
                        x, delta = x[-1:], delta[-1:]
                    x = x.float() + delta.float()
            if self.speculative and (prefill or verify) and i in TAPS:
                taps.append(x)
        if taps:
            r.draft.update(r, taps, positions, rows)
        # Keep RMSNorm and the vocabulary GEMM at the verifier width.
        # Only the first prediction is visible to the K=0 commit kernel.
        if single:
            x = F.pad(x, (0, 0, 0, 7))
        pred = vocab(r, _rms(x, r.norm), 1)
        if single:
            pred = pred[:1]
        if prefill:
            r.mark(25)
        return pred

    @inference
    def link_views(self):
        """Compile Observer with the two most recent Planner embeddings as reference."""
        with self.lock:
            if self.views.get("planner") != 2 or self.views.get("observer") != 4:
                raise ValueError("Expected two Planner and four Observer slots")
            key = ("observer", "recent")
            if key in self.roots:
                raise ValueError("Reference already bound")

            self._parallel_views(key, ("observer", "suffix"), reference=True)

    def _parallel_views(self, key, source, *, reference=False):
        import copy

        import torch

        if self.peer_vision is None:
            self.peer_vision = (
                copy.deepcopy(self.vision).to(1),
                self.pos.to(1),
                tuple(t.to(1) for t in self.rot),
            )
            torch.cuda.synchronize(1)

        def make(r):
            a = self.roots[source][r.device].copy()
            a["parallel_views"] = True
            if r.device == 0:
                if reference:
                    a["reference"] = self.roots["planner"][0]["saved"]
                a["input"] = a["input"][:1]
                a["staging"] = a["staging"][: 128 + a["input"].nbytes]
            elif r.device == 1:
                with r.active():
                    a["input"] = torch.zeros(
                        1, 512, 512, 3, dtype=torch.uint8, device=1
                    )
                    a["staging"] = torch.empty(
                        128 + a["input"].nbytes, dtype=torch.uint8, pin_memory=True
                    )
            return a

        self.prepare(key, make, self._forward)

    def _planner_key(self, prefix):
        source = ("planner", "suffix") if prefix else "planner"
        if not self.parallel_planner:
            return source
        key = ("parallel", source)
        if key not in self.roots:
            self._parallel_views(key, source)
        return key

    def _stage_pair(self, key, images):
        for i, view in enumerate(images):
            self.roots[key][i]["staging"].numpy()[128:].reshape(view.shape)[:] = view

    @inference
    def observe(self, after, epoch, *, host=False):
        """Reuse one explicit pre-motion reference, transferring only the current views."""
        if after.shape != (2, 512, 512, 3) or after.dtype != np.uint8:
            raise ValueError("Expected two current views")
        with self.lock:
            if epoch != self.epoch or not self.reference_valid:
                raise ValueError("Stale Planner observation")
            key = ("observer", "recent")
            self._stage_pair(key, after)
            self.last_tokens = self.run(
                key,
                len(self.prompts["observer"]),
                self.capacity,
                host=host,
                speculate=self.speculative,
            )
            return self.tok.decode(self.last_tokens, skip_special_tokens=True)

    @inference
    def generate(
        self, role, image, *, host=False, speculate=None, prefix=False, chain=False
    ):
        """Run a compiled role prompt with fresh RGB views in prompt order."""
        count = self.views[role]
        expected = (512, 512, 3) if count == 1 else (count, 512, 512, 3)
        if image.shape != expected or image.dtype != np.uint8:
            raise ValueError(f"Expected RGB8 shaped {expected}")
        with self.lock:
            if role == "planner":
                self.reference_valid = False
            if role == "planner" and self.parallel_planner:
                key = self._planner_key(prefix)
                self._stage_pair(key, image)
            else:
                key = (role, "suffix") if prefix else role
                self.roots[role][0]["staging"].numpy()[128:].reshape(image.shape)[:] = (
                    image
                )
            self.last_tokens = self.run(
                key,
                len(self.prompts[role]),
                self.capacity,
                host=host,
                speculate=self.speculative if speculate is None else speculate,
                chain=chain,
            )
            if role == "planner":
                self.epoch += 1
                self.reference_valid = True
            if chain:
                return None
            return self.tok.decode(self.last_tokens, skip_special_tokens=True)
