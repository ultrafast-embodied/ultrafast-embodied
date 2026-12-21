"""Express three native DeepStack masked-scatter injections using their exact visual-token row indices."""

import json
import os
from pathlib import Path
import sys
import onnx
from onnx import TensorProto, helper

root = Path(os.environ["NATIVE_ROOT"])
out = root / "tensorrt"
original = root / "tensorrt/deploy/onnx"
target = out / "llm_visual_indices_bf16.onnx"
if sys.argv[1] == "prepare":
    model = onnx.load(original / "llm_bf16.onnx", load_external_data=True)
    original_ops = len(model.graph.node)
    # Native masked_scatter flattens [1,S,2048], emitting a NonZero for each
    # hidden dimension. Each visual row is written exactly once and in token order.
    scatters = [n for n in model.graph.node if n.name in ("/ScatterND", "/ScatterND_1", "/ScatterND_2")]
    assert len(scatters) == 3 and sum(n.op_type == "NonZero" for n in model.graph.node) == 3
    changes = []
    for i, n in enumerate(scatters):
        assert n.op_type == "ScatterND" and n.input[0].startswith("/ConstantOfShape")
        old = list(n.input)
        n.input[1] = "visual_token_indices"
        n.input[2] = f"deepstack_{i}"
        changes.append({"scatter": n.name, "old_inputs": old, "new_inputs": list(n.input)})
    keep = set(o.name for o in model.graph.output)
    used = []
    for n in reversed(model.graph.node):
        if keep.intersection(n.output):
            used.append(n)
            keep.update(n.input)
    del model.graph.node[:]
    model.graph.node.extend(reversed(used))
    assert sum(n.op_type == "NonZero" for n in model.graph.node) == 0
    assert "visual_pos_masks" not in keep
    idx = next(i for i, x in enumerate(model.graph.input) if x.name == "visual_pos_masks")
    model.graph.input[idx].CopyFrom(
        helper.make_tensor_value_info("visual_token_indices", TensorProto.INT64, [128, 2])
    )
    assert all(t.name in keep for t in model.graph.initializer)
    onnx.save(model, target)
    (out / "llm_index_conversion.json").write_text(
        json.dumps(
            dict(
                original_nodes=original_ops,
                transformed_nodes=len(model.graph.node),
                changes=changes,
                trained_initializers_preserved=len(model.graph.initializer),
            ),
            indent=2,
        )
        + "\n"
    )
    print("Built graph-compatible ONNX", target, flush=True)
elif sys.argv[1] == "build":
    from trt.build_tensorrt_engine import build_engine, derive_shapes_with_hint

    lo, opt, hi = derive_shapes_with_hint(
        str(target), opt_seq_lens=dict(seq_len=149, sequence_length=149), max_batch=1
    )
    # Every qualifying input contains two sets of 64 visual placeholders.
    for k in ("inputs_embeds", "attention_mask", "position_ids"):
        i = 2 if k == "position_ids" else 1
        a = list(lo[k])
        a[i] = 134
        lo[k] = tuple(a)
    print("Shapes", lo, opt, hi, flush=True)
    build_engine(
        onnx_path=str(target),
        engine_path=str(out / "llm_visual_indices_bf16.engine"),
        precision="bf16",
        workspace_mb=8192,
        min_shapes=lo,
        opt_shapes=opt,
        max_shapes=hi,
    )
    assert (out / "llm_visual_indices_bf16.engine").stat().st_size > 1000000000
else:
    raise ValueError(sys.argv[1])
