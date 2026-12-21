"""Build one dynamic N1.7 pipeline using the official optimized export and builder."""
import json
import shutil
from unittest.mock import patch


def generate(folder, graph, cfg, view, observation):
    from support import local_weights
    from gr00t.data.embodiment_tags import EmbodimentTag
    from trt import export_onnx_n1d7 as exporter
    from trt.build_tensorrt_engine import build_full_pipeline

    def sample(policy, dataset, traj_idx=0):
        return observation(policy)

    args = exporter.ExportConfig(
        model_path=str(view), dataset_path="frozen-libero",
        embodiment_tag=EmbodimentTag.resolve(cfg["embodiment_tag"]), output_dir=str(graph),
        export_mode="full_pipeline", execution_profile="optimized", quantization="none", batch_size=1,
    )
    # Supply a benchmark observation instead of loading a LeRobot episode.
    with local_weights(cfg), patch.object(exporter, "LeRobotEpisodeLoader", return_value=[None]), \
            patch.object(exporter, "prepare_observation", side_effect=sample):
        exporter.main(args)
    metadata = graph / "export_metadata.json"
    # The sample sets the preferred shape. Isaac declares the sequence axes dynamic.
    hint = json.loads(metadata.read_text())["llm_seq_len"]
    print(f"Building the shared TensorRT pipeline with opt length {hint}", flush=True)
    build_full_pipeline(onnx_dir=str(graph), engine_dir=str(folder), precision="bf16", workspace_mb=4096)
    shutil.copy2(metadata, folder / metadata.name)


def enable(policy, engines):
    import torch
    from trt.trt_model_forward import setup_tensorrt_engines
    setup_tensorrt_engines(policy, str(engines), mode="n17_full_pipeline")
    head = policy.model.action_head
    dtype = head._trt_optimization_runner.action_encoder_engine.dtype_of("actions")
    head.init_actions = torch.empty((1, 40, 132), dtype=dtype, device="cuda")
