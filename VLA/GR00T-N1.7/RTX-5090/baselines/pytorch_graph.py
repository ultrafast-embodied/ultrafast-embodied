"""Adapted for LIBERO with supplied noise and block spans from NaiveRT (Apache-2.0).
Copyright 2026 NaiveAI. gr00t-naivert 87c8a69, gr00t_fixed_backbone.py and
experiments/gr00t/profile_graph_breakdown.py (OfficialGraph).

Frozen prompt/layout Qwen3-VL execution, no per-request device metadata reads.

Equations and ordering follow Transformers 4.57.3 Qwen3-VL (Apache-2.0).
Static metadata must be validated on CPU before uploading sensor pixels.
Weights are frozen for the session; changing prompt/grid requires a new session.
"""
import torch
from transformers.feature_extraction_utils import BatchFeature
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    apply_rotary_pos_emb_vision,
    eager_attention_forward,
    ALL_ATTENTION_FUNCTIONS,
    create_causal_mask,
)
from contextlib import nullcontext
from unittest.mock import patch
import numpy as np
from gr00t.policy.gr00t_policy import _rec_to_dtype, MessageType


class FixedLayoutBackbone:
    @torch.inference_mode()
    def __init__(self, backbone, cpu_inputs):
        if backbone.training:
            raise ValueError("fixed backbone requires eval")
        self.model = backbone.model.model
        self.visual = self.model.visual
        self.text = self.model.language_model
        self.cpu = {}
        for key in ("input_ids", "attention_mask", "image_grid_thw"):
            value = cpu_inputs[key]
            if value.device.type != "cpu":
                raise ValueError("layout construction requires CPU metadata")
            self.cpu[key] = value.clone()
        ids = self.cpu["input_ids"]
        grid = self.cpu["image_grid_thw"]
        if ids.ndim != 2 or ids.shape[0] != 1 or grid.ndim != 2 or grid.shape[1] != 3:
            raise ValueError("requires batch-one image layout")
        if torch.any(ids == self.model.config.video_token_id):
            raise ValueError("video-token layout is unsupported")
        self.device = next(self.model.parameters()).device
        self.gpu = {k: v.to(self.device) for k, v in self.cpu.items()}
        self.pixel_shape = tuple(cpu_inputs["pixel_values"].shape)
        self.pixel_dtype = cpu_inputs["pixel_values"].dtype
        self.lengths = tuple(h * w for t, h, w in grid.tolist() for _ in range(t))
        self.cu_seqlens = (
            torch.tensor([0, *self.lengths], dtype=torch.int32)
            .cumsum(0, dtype=torch.int32)
            .to(self.device)
        )
        self.max_seqlen = max(self.lengths)
        self.image_mask = self.gpu["input_ids"] == self.model.config.image_token_id
        self.attention_mask = self.gpu["attention_mask"] == 1
        cpu_mask = (ids == self.model.config.image_token_id).flatten()
        n_visual = sum(self.lengths) // self.visual.spatial_merge_size**2
        if int(cpu_mask.sum()) != n_visual:
            raise ValueError("image placeholder count does not match grid")
        self.positions = cpu_mask.nonzero().flatten().to(self.device)
        self.token_embeddings = self.model.get_input_embeddings()(self.gpu["input_ids"])
        self.patch_positions = self.visual.fast_pos_embed_interpolate(self.gpu["image_grid_thw"])
        rotary = self.visual.rot_pos_emb(self.gpu["image_grid_thw"])
        emb = torch.cat((rotary, rotary), dim=-1)
        self.vision_positions = (emb.cos(), emb.sin())
        self.position_ids, _ = self.model.get_rope_index(
            self.gpu["input_ids"], self.gpu["image_grid_thw"], attention_mask=self.gpu["attention_mask"]
        )
        self.cache_position = torch.arange(ids.shape[1], device=self.device)
        self.text_positions = self.text.rotary_emb(self.token_embeddings, self.position_ids)
        self.causal_mask = create_causal_mask(
            config=self.text.config,
            input_embeds=self.token_embeddings,
            attention_mask=self.gpu["attention_mask"],
            cache_position=self.cache_position,
            past_key_values=None,
            position_ids=self.position_ids[0],
        )
        self.text_flash_kwargs = {}
        if self.text.config._attn_implementation == "flash_attention_2":
            if self.causal_mask is not None:
                raise ValueError("fixed text FA2 currently requires an unpadded prompt")
            from transformers.modeling_flash_attention_utils import (
                _is_packed_sequence,
                prepare_fa_kwargs_from_position_ids,
            )

            if bool(_is_packed_sequence(self.position_ids[0], 1)):
                (cu_q, cu_k), (max_q, max_k) = prepare_fa_kwargs_from_position_ids(self.position_ids[0])
                self.text_flash_kwargs = dict(
                    cu_seq_lens_q=cu_q,
                    cu_seq_lens_k=cu_k,
                    max_length_q=int(max_q),
                    max_length_k=int(max_k),
                )

    def bind(self, inputs):
        """Validate the layout before reusing device constants."""
        for key, expected in self.cpu.items():
            actual = inputs[key]
            if (
                actual.device.type != "cpu"
                or actual.dtype != expected.dtype
                or not torch.equal(actual, expected)
            ):
                raise ValueError(f"fixed backbone layout changed: {key}")
        if (
            tuple(inputs["pixel_values"].shape) != self.pixel_shape
            or inputs["pixel_values"].dtype != self.pixel_dtype
        ):
            raise ValueError("fixed backbone pixel layout changed")

    def _vision_attention(self, attn, hidden):
        n = hidden.shape[0]
        q, k, v = attn.qkv(hidden).reshape(n, 3, attn.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
        q, k = apply_rotary_pos_emb_vision(q, k, *self.vision_positions)
        tensors = [x.transpose(0, 1).unsqueeze(0) for x in (q, k, v)]
        interface = (
            eager_attention_forward
            if attn.config._attn_implementation == "eager"
            else ALL_ATTENTION_FUNCTIONS[attn.config._attn_implementation]
        )
        if attn.config._attn_implementation == "flash_attention_2":
            output = interface(
                attn,
                *tensors,
                attention_mask=None,
                scaling=attn.scaling,
                dropout=0.0,
                cu_seq_lens_q=self.cu_seqlens,
                cu_seq_lens_k=self.cu_seqlens,
                max_length_q=self.max_seqlen,
                max_length_k=self.max_seqlen,
                is_causal=False,
            )[0]
        else:
            splits = [torch.split(x, self.lengths, dim=2) for x in tensors]
            outputs = [
                interface(
                    attn,
                    q,
                    k,
                    v,
                    attention_mask=None,
                    scaling=attn.scaling,
                    dropout=0.0,
                    is_causal=False,
                )[0]
                for q, k, v in zip(*splits)
            ]
            output = torch.cat(outputs, dim=1)
        return attn.proj(output.reshape(n, -1).contiguous())

    @torch.inference_mode()
    def forward(self, pixel, span):
        with span("KVp"):
            hidden = self.visual.patch_embed(pixel) + self.patch_positions
        with span("KV"):
            deep = []
            for i, block in enumerate(self.visual.blocks):
                hidden = hidden + self._vision_attention(block.attn, block.norm1(hidden))
                hidden = hidden + block.mlp(block.norm2(hidden))
                if i in self.visual.deepstack_visual_indexes:
                    index = self.visual.deepstack_visual_indexes.index(i)
                    deep.append(self.visual.deepstack_merger_list[index](hidden))
        with span("KVm"):
            visual = self.visual.merger(hidden)
            hidden = self.token_embeddings.clone()
            hidden.index_copy_(1, self.positions, visual.unsqueeze(0))
        with span("KT"):
            for i, layer in enumerate(self.text.layers):
                hidden = layer(
                    hidden,
                    attention_mask=self.causal_mask,
                    position_ids=None,
                    past_key_values=None,
                    cache_position=self.cache_position,
                    position_embeddings=self.text_positions,
                    **self.text_flash_kwargs,
                )
                if i < len(deep):
                    hidden = hidden.clone()
                    hidden.index_add_(1, self.positions, deep[i].unsqueeze(0))
        # Isaac reads the last captured decoder output before the final norm.
        return BatchFeature(
            dict(
                backbone_features=hidden,
                backbone_attention_mask=self.attention_mask,
                image_mask=self.image_mask,
            )
        )


class OfficialGraph:
    """One GPU graph per fixed prompt and image layout. CPU policy I/O stays eager."""

    def __init__(self, policy, marks):
        self.policy = policy
        self.processor = policy.processor
        self.language_key = policy.language_key
        self.layout = {}
        self.graph = None
        self.marks = marks
        self.span = marks.span if marks and "PRE" in marks.labels else lambda _: nullcontext()
        self.stream = torch.cuda.Stream()

    def _preprocess(self, obs):
        # Same conversion, processor and collator as Gr00tPolicy._get_action.
        self.policy.check_observation(obs)
        (sample,) = self.policy._unbatch_observation(obs)
        step = self.policy._to_vla_step_data(sample)
        item = self.policy.processor([{"type": MessageType.EPISODE_STEP.value, "content": step}])
        batch = _rec_to_dtype(self.policy.collate_fn([item]), torch.bfloat16)
        states = {
            k: np.stack([step.states[k]]) for k in self.policy.modality_configs["state"].modality_keys
        }
        return batch["inputs"], states

    def _compute(self):
        head = self.policy.model.action_head
        with self.marks.span("model") if self.marks else nullcontext():
            features = self.fixed.forward(self.inputs["pixel_values"], self.span)
            with self.span("KP"):
                encoded = head._encode_features(features, self.inputs)

            # The capture uses the supplied noise buffer instead of capturing a random draw.
            def initial(*, size, device, dtype):
                if (
                    tuple(size) != self.noise.shape
                    or device != self.noise.device
                    or dtype != self.noise.dtype
                ):
                    raise ValueError("Unexpected GR00T initial action request")
                return self.noise

            with patch.object(torch, "randn", initial):
                out = head.get_action_with_features(
                    encoded.backbone_features,
                    encoded.state_features,
                    self.inputs.embodiment_id,
                    features,
                    self.inputs,
                )
        return out.action_pred.float()

    def _capture(self, batch, noise):
        self.fixed = FixedLayoutBackbone(self.policy.model.backbone, batch)
        self.layout.update(self.fixed.cpu)
        self.inputs = BatchFeature({k: v.cuda().clone() for k, v in batch.items()})
        self.noise = noise.cuda().clone()
        if self.marks and "PRE" in self.marks.labels:
            self.marks.install_graph_head(self.policy.model.action_head)
        for _ in range(2):
            self._compute()
        self.stream.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=self.stream):
            self.output = self._compute()

    @torch.inference_mode()
    def infer(self, obs, noise):
        batch, states = self._preprocess(obs)
        # Wait for any marker reset on the caller's stream before replay.
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            if self.graph is None:
                self._capture(batch, noise)
            self.fixed.bind(batch)
            if batch.keys() != self.inputs.keys():
                raise ValueError("Input fields changed after capture")
            for key, dst in self.inputs.items():
                dst.copy_(batch[key], non_blocking=True)
            self.noise.copy_(noise, non_blocking=True)
            self.graph.replay()
            actions = self.output.cpu().numpy()
        decoded = self.policy.processor.decode_action(actions, self.policy.embodiment_tag, states)
        result = {k: v.astype(np.float32) for k, v in decoded.items()}
        self.policy.check_action(result)
        return result

    def close(self):
        self.stream.synchronize()
        self.graph.reset()
