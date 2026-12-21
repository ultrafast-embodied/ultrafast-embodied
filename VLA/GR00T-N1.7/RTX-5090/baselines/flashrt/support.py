"""Explicit source selection and fixed input construction; no GPU work at import."""
import contextlib
import os
from pathlib import Path
import sys
from unittest.mock import patch

UPSTREAM = 'f0653da8ed18505d2bd2177c78f9eac6cb6626ee'
REFERENCE = 'c56f54128d92f743889b7e4cecfc1ceafd88739e'


def configure(config, flashrt_source):
    if config['reference_commit'] != REFERENCE:
        raise ValueError('Use the prescribed Isaac-GR00T reference')
    if any(n == 'gr00t' or n.startswith('gr00t.') for n in sys.modules):
        raise RuntimeError('Select reference sources before importing gr00t')
    for name, module in tuple(sys.modules.items()):
        if name.startswith('__editable___gr00t_'):
            module.MAPPING.clear()
            module.NAMESPACES.clear()
    sys.path[:0] = [str(Path(flashrt_source).resolve()), config['reference']]
    os.environ.update(HF_HUB_OFFLINE='1', NO_ALBUMENTATIONS_UPDATE='1',
                      FLASHRT_GROOT_N17_BB_FUSED='1', FLASHRT_GROOT_N17_BB_NVFP4='',
                      FLASHRT_GROOT_N17_DIT_PDL='1', FLASHRT_GROOT_N17_CK_NVFP4='1')
    return config


@contextlib.contextmanager
def local_weights(config):
    from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor
    with contextlib.ExitStack() as stack:
        for cls in (Qwen3VLForConditionalGeneration, Qwen3VLProcessor):
            original = cls.from_pretrained
            def load(name, *args, _original=original, **kwargs):
                if str(name) == 'nvidia/Cosmos-Reason2-2B':
                    name = config['cosmos_checkpoint']
                return _original(name, *args, **dict(kwargs, local_files_only=True))
            stack.enter_context(patch.object(cls, 'from_pretrained', side_effect=load))
        yield


def fixture(processor, tag, hw, prompt, seed=11):
    import numpy as np
    cfg = processor.modality_configs[tag.value]
    rng = np.random.default_rng(seed)
    obs = dict(video={}, state={}, language={})
    for key in cfg['video'].modality_keys:
        obs['video'][key] = rng.integers(0, 256, (1, len(cfg['video'].delta_indices), *hw, 3), dtype=np.uint8)
    for key in cfg['state'].modality_keys:
        dim = int(processor.state_action_processor.norm_params[tag.value]['state'][key]['dim'])
        obs['state'][key] = rng.uniform(-.3, .3, (1, len(cfg['state'].delta_indices), dim)).astype(np.float32)
        if key == 'eef_9d':
            obs['state'][key][..., 3:] = [1, 0, 0, 0, 1, 0]
    obs['language'][cfg['language'].modality_keys[0]] = [[prompt]]
    return obs
