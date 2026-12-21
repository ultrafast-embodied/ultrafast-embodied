# A800 prefill and Molmo

[The runtime](../../../runtime/) uses BF16 and eight-way tensor parallelism. [Build the 31 libraries](../README.md#1-build-and-verify) from [source](source/). The launcher sets `LENTO_A800_LIB` to the active build's `a800/` directory.

## 1. Graph selection

The runtime chooses a graph from the input, cache hits and layout. [policy.py](policy.py) uses the graph key and padded row count to select a schedule from [lento.json](lento.json). Unsupported shapes follow the original graph capture path.

| Key | Workload | Supported rows, including padding |
| --- | --- | --- |
| `rolling` | Planner with a variable suffix | 512 to 56,832 in steps of 256 |
| `text` | Text preview | 3,328, 3,584, 3,840 or 4,096 |
| `turn` | Observer with four images | 1,536, 1,792, 2,048, 2,304, 2,560, 3,072, 4,096 or 8,192 |

The table lists supported shapes. Only a subset has been benchmarked.

## 2. Tiling and weight packing

A 4,096-row graph uses four 768-row tiles and a final 1,024-row tile. An 8,192-row graph starts with 2,048 rows and then uses four 1,536-row tiles. Tiling preserves the graph's external shape.

The MLP and tensor-parallel reductions run on separate streams and reuse packed weights. Above 40,960 rows, only the up projection uses packed weights. The Observer keeps its own Gated DeltaNet and attention paths.

## 3. Molmo

[molmo.json](molmo.json) configures fixed-camera crops, vision encoding, image prefixes, text suffixes and decode widths of 1, 2 and 8. General image queries retain their original path. Packing checks shared weight views bit for bit.

Run `bash RUA/Lento-1.0/scripts/run.sh --check` from the repository root to exercise [dispatch, tile boundaries and reductions](../../../benchmarks/official/test_a800.py).
