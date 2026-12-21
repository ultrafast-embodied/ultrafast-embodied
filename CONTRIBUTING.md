# Contributing to Ultrafast-Embodied

Thank you for your interest in contributing.

## Scope

- `VLA/GR00T-N1.7/`: Single-GPU GR00T N1.7 inference runtimes, CUDA/Triton kernels, and benchmarks for RTX 4090 and RTX 5090.
- `RUA/Lento-1.0/`: Multi-GPU Lento 1.0 inference runtime, SM80 CUDA kernels, and LIBERO-10 evaluation scripts.
- `docs/` and `scripts/`: Cross-project setup, data preparation, correctness checks, and reproducibility guides.

## Before Opening a Pull Request

1. Keep credentials, tokens, private paths, machine identifiers, and large binary artifacts (model weights, build outputs, source archives) out of Git.
2. Verify bundled files and manifests locally from the repository root:
   ```bash
   python3 VLA/GR00T-N1.7/scripts/quickstart.py --check
   (cd VLA/GR00T-N1.7/RTX-4090/config && sha256sum -c frames.sha256)
   (cd VLA/GR00T-N1.7/RTX-4090/tests/ultrafast && sha256sum -c SHA256SUMS)
   (cd RUA/Lento-1.0 && sha256sum -c benchmarks/official/launcher.sha256)
   ```
3. If your change affects GPU kernels or runtime behavior, follow [docs/correctness.md](docs/correctness.md) and [docs/benchmark.md](docs/benchmark.md) and include the GPU model, driver/CUDA version, and summary metrics in the PR description.
4. Preserve third-party licenses and update [NOTICE](NOTICE) whenever adding or adapting external code.

## Licensing

By contributing to this repository, you agree that your original contributions are licensed under the [Apache License 2.0](LICENSE).
