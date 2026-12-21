"""CPU observation + noise -> CPU FP32 actions, with complete FlashRT vision.

Initialization uses the official
model to prepare calibration/layout; no official model is retained for serving.
"""
import gc
import numpy as np
import torch
from frontend import make_frontend
from support import fixture, local_weights


class Runtime:
    @torch.inference_mode()
    def __init__(self, checkpoint, image_size, prompt, *, recipe, config,
                 calibration_observation=None):
        from gr00t.policy.gr00t_policy import Gr00tPolicy
        self.image_size, self.prompt = tuple(image_size), prompt
        self.closed = False
        with local_weights(config):
            policy = Gr00tPolicy(config['embodiment_tag'], checkpoint, device='cuda')
        self.processor, self.tag = policy.processor, policy.embodiment_tag
        self.language_key = policy.language_key
        self.cameras = tuple(policy.modality_configs['video'].modality_keys)
        self.frames = len(policy.modality_configs['video'].delta_indices)
        observation = calibration_observation
        if observation is None:
            observation = fixture(self.processor, self.tag, self.image_size, prompt)
        fixed = self._preprocess(observation)
        self.layout = {k: fixed[k].cpu().clone() for k in ('input_ids', 'attention_mask', 'image_grid_thw')}
        grid = fixed['image_grid_thw']
        grids = grid.tolist()
        # RTX's batched FA2 path assumes equal per-image lengths. Reject rather
        # than silently merge frames or change the input layout.
        if len(grids) != len(self.cameras) * self.frames or any(t != 1 for t, h, w in grids) or len({h*w for t,h,w in grids}) != 1:
            raise ValueError(f'Expected equal image grids matching cameras and frames, got {grids}')
        model = policy.model.backbone.model.model
        ids = fixed['input_ids'].cuda()
        pixels = fixed['pixel_values'].to('cuda', dtype=torch.bfloat16)
        grid_gpu = grid.cuda()
        if len(model.visual.blocks) != 24:
            raise ValueError('This adapter requires the prescribed 24-layer ViT')
        # Initialization/calibration only. These image-dependent tensors are
        # never used as serving inputs; every infer recomputes complete vision.
        patch_features = model.visual.patch_embed(pixels) + model.visual.fast_pos_embed_interpolate(grid_gpu)
        image_features, _ = model.visual(pixels, grid_thw=grid_gpu)
        embeds = model.language_model.embed_tokens(ids)
        mask = ids == model.config.image_token_id
        embeds = embeds.masked_scatter(mask.unsqueeze(-1).expand_as(embeds), image_features.to(embeds.dtype))
        positions, _ = model.get_rope_index(ids, grid_gpu, attention_mask=fixed['attention_mask'].cuda())
        cos, sin = model.language_model.rotary_emb(embeds, positions)
        init = dict(pixel_features=patch_features.float().cpu(), llm_input_embeds=embeds.float().cpu(),
                    visual_pos_masks=mask.cpu(), grid_thw=grid.cpu(), rope_cos=cos.cpu(), rope_sin=sin.cpu())
        # Upstream's fixed-layout contract reads tensor version counters.
        # Inference tensors have none; keep ordinary CPU initialization tensors.
        with torch.inference_mode(False):
            init = {key: value.clone() for key, value in init.items()}
        del model, policy, patch_features, image_features, embeds, pixels, ids, positions, cos, sin
        gc.collect()
        torch.cuda.empty_cache()

        self.frontend = make_frontend(checkpoint, recipe, self.tag.value)
        self.frontend.input_pixels = fixed['pixel_values']
        self.frontend.input_ids = fixed['input_ids']
        self.frontend.set_prompt(aux=init, prompt=prompt)
        del init
        self.frontend._capture_backbone_graph()
        noise = torch.zeros((1, 40, 132), dtype=torch.bfloat16)
        # Complete graph construction before timing; no lazy captures in infer.
        self.infer(observation, noise)
        if not hasattr(self.frontend, '_k_dit_graph'):
            raise RuntimeError('Action Graph was not captured')
        self.manifest = dict(recipe=recipe, image_size_hw=self.image_size,
                             grids=grids, tokens=int(fixed['input_ids'].shape[1]),
                             embodiment_tag=self.tag.value, cameras=self.cameras, frames_per_view=self.frames,
                             vit_layers=24, main_merger=True, deepstack=True,
                             backbone_graph=True, action_graph=True,
                             patch_and_merger_precision='FP16; FlashRT GEMM / elementwise kernels',
                             calibration='initialization observation; not yet an accuracy-qualified calibration set')

    def _preprocess(self, observation):
        # Same public processor entry used by the delivered Runtime's setup.
        # All observation-dependent preprocessing stays inside infer.
        if observation['language'][self.language_key] != [[self.prompt]]:
            raise ValueError('Create a new instance when the prompt changes')
        for key in self.cameras:
            value = observation['video'][key]
            if value.dtype != np.uint8 or value.shape != (1, self.frames, *self.image_size, 3):
                raise ValueError(f'Unexpected image layout for {key}')
        parsed = {'video.' + k: v for k, v in observation['video'].items()}
        parsed.update({'state.' + k: v for k, v in observation['state'].items()})
        parsed[self.language_key] = [self.prompt]
        return self.processor.process_observation(parsed, self.tag)

    @torch.inference_mode()
    def infer(self, observation, initial_noise):
        if self.closed:
            raise RuntimeError('Runtime is closed')
        if initial_noise.device.type != 'cpu' or initial_noise.dtype != torch.bfloat16 or tuple(initial_noise.shape) != (1, 40, 132):
            raise ValueError('Expected CPU BF16 noise [1,40,132]')
        inputs = self._preprocess(observation)
        for key, expected in self.layout.items():
            if not torch.equal(inputs[key].cpu(), expected):
                raise ValueError(f'Fixed layout changed: {key}; create a new instance')
        self.frontend.replay_pixels(inputs['pixel_values'])
        normalized = self.frontend.infer(inputs['state'], initial_noise=initial_noise)
        actions = self.processor.decode_action(normalized.float().cpu().numpy(), self.tag, observation['state'])
        return {key: value.astype(np.float32) for key, value in actions.items()}

    def close(self):
        if not self.closed:
            self.closed = True
            del self.frontend
            gc.collect()
