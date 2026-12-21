"""Supply two synchronized LIBERO cameras to the native NVIDIA N1.7 exporter."""

import os
from pathlib import Path
import sys
import numpy as np
import torch
from gr00t.deployment.modes import ExportMode
from gr00t.data.embodiment_tags import EmbodimentTag
from data import observation

root = Path(os.environ["NATIVE_ROOT"])

torch.set_num_threads(4)
torch.manual_seed(2601)
deploy = root / "tensorrt/deploy"
fixture = next(iter(sorted((root / "inputs/calibration").glob("t00*.npz"))))
with np.load(fixture) as z:
    obs = observation(z["images"], z["state"], str(z["prompt"].item()))
if sys.argv[1] == "export":
    from trt import export_onnx_n1d7 as exporter

    exporter.LeRobotEpisodeLoader = lambda **kw: [None]
    exporter.prepare_observation = lambda *args, **kwargs: obs
    exporter.main(
        exporter.ExportConfig(
            model_path=str(root / "checkpoint"),
            dataset_path=str(root / "inputs"),
            output_dir=str(deploy / "onnx"),
            embodiment_tag=EmbodimentTag.LIBERO_PANDA,
            export_mode=ExportMode.full_pipeline,
            execution_profile="optimized",
            quantization="none",
            batch_size=1,
        )
    )
    assert len(list((deploy / "onnx").glob("*.onnx"))) == 8
elif sys.argv[1] == "build":
    import build_trt_pipeline as pipeline

    pipeline.main(
        pipeline.PipelineConfig(
            model_path=str(root / "checkpoint"),
            dataset_path=str(root / "inputs"),
            output_dir=str(deploy),
            embodiment_tag="LIBERO_PANDA",
            export_mode=ExportMode.full_pipeline,
            execution_profile="optimized",
            quantization="none",
            batch_size=1,
            steps="build",
            workspace=8192,
        )
    )
    assert len(list((deploy / "engines").glob("*.engine"))) == 8
else:
    raise ValueError(sys.argv[1])
