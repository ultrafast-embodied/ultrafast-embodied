# Models and data

## 1. VLA

For online setup, enable access to the checkpoint and [Cosmos-Reason2-2B](https://huggingface.co/nvidia/Cosmos-Reason2-2B). Use a Hugging Face login or inject `HF_TOKEN` through a secret manager. The [launcher](../VLA/GR00T-N1.7/scripts/quickstart.py) downloads pinned revisions.

| GPU | Checkpoint | Cosmos files | Benchmark input |
|---|---|---|---|
| RTX 4090 | [GR00T-N1.7-LIBERO](https://huggingface.co/nvidia/GR00T-N1.7-LIBERO), `libero_10/` | [Processor and tokenizer](../VLA/GR00T-N1.7/RTX-4090/config/cosmos.sha256), plus backbone weights for GR00T Official, CUDA Graph timing and vendor baselines | [20 fixed frames](../VLA/GR00T-N1.7/RTX-4090/config/held_frames/) |
| RTX 5090 | [GR00T-N1.7-LIBERO](https://huggingface.co/nvidia/GR00T-N1.7-LIBERO), `libero_10/` | Full snapshot | [20 fixed observations](../VLA/GR00T-N1.7/RTX-4090/config/held_frames/) |

`--libero` uses the fine-tuned `libero_10/` weights on both GPUs. The launcher fetches [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO/tree/8f1084e3132a39270c3a13ebe37270a43ece2a01) automatically. To stage it separately, run `python3 scripts/prepare_data.py libero`. Use the same `--root PATH` here and `--data-root PATH` on the launcher if relocating it.

On 4090, the vendor baselines need the full Cosmos backbone even for verification. [Pinned archives](../VLA/GR00T-N1.7/RTX-4090/baselines/sources.py) provide both Isaac revisions, selected vendor sources and LIBERO under `--cache`. Omit `--isaac` and `--data-root`. The [80 calibration frames](../VLA/GR00T-N1.7/RTX-4090/config/calibration/baselines/manifest.json) are separate from the 20 timing frames.

On 5090, `--baselines all` caches [FlashRT and CUTLASS](../VLA/GR00T-N1.7/scripts/_suite_5090.py) and requires the TensorRT exporter in the pinned Isaac-GR00T checkout. With `--libero`, this suite uses `<cache>/sim-data` unless you set `--data-root`. See the [5090 timing protocols](benchmark.md#1-vla) for measurement conditions.

After a successful online run, append `--offline` to the same command to reuse the cache. For [explicit local paths](../VLA/GR00T-N1.7/docs/quickstart.md#4-offline-and-diagnostic-runs), point `--checkpoint` directly at the directory containing `config.json` and both weight shards.

## 2. RUA

For a clean host, preview the downloads, then run the [data preparer](../scripts/prepare_data.py) once. It uses the pinned [Hugging Face revisions](../RUA/Lento-1.0/docs/models.json), [FastSAM](https://github.com/ultralytics/assets/releases/download/v8.4.0/FastSAM-x.pt) and LIBERO. It verifies each file before publishing it. Supply `HF_TOKEN` through the environment if required.

```bash
python3 scripts/prepare_data.py rua --plan
python3 scripts/prepare_data.py rua
```

Default output is `~/.cache/lento-ultrafast/{models,LIBERO}`. Rerun to resume a partial download or append `--offline` to verify the cache. Existing mismatches stop the download. Use `--root PATH` for a new location and export the two paths printed at completion. Explicit paths take priority over local directories and the cache.

For **existing data**, skip the download and export absolute paths in the same shell.

```bash
export VLA_MODELS="$HOME/models"
export LIBERO_ASSETS="$HOME/LIBERO/libero/libero/assets"
```

| Directory | Required contents |
|---|---|
| `VLA_MODELS` | `Lento-1.0/`, `Qwen3.8-27B-DFlash2/`, `Molmo2-8B/`, `siglip2-base-patch16-224/` and `FastSAM-x.pt` |
| `LIBERO_ASSETS` | `stable_hope_objects/`, `stable_scanned_objects/` and `turbosquid_objects/` |

Match the [model manifest](../RUA/Lento-1.0/docs/models.json). If either path changes, rerun [setup](environment.md#2-rua) to refresh the local links.
