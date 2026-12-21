"""Diagnostic-only GPU spans, inserted before graph capture in a fresh worker."""
import ast
import contextlib
import ctypes
import inspect
import textwrap
import time

import torch

# Concurrent streams must never update the same slot. The two KP side-stream
# activities and the first KE are counted separately and merged after replay.
BLOCKS = ("PRE", "KVp", "KV", "KVm", "KT", "KP", "KE", "DiT", "KO", "KU", "POST")
labels = ["model"]
buffer = lib = None


def initialize(path, detailed):
    global buffer, lib
    if detailed:
        labels.extend((*BLOCKS, "KP_side", "KE_side"))
    buffer = torch.zeros((len(labels), 4), device="cuda", dtype=torch.int64)
    lib = ctypes.CDLL(str(path))
    lib.stamp.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]


def stamp(label, finish, stream=None):
    stream = torch.cuda.current_stream().cuda_stream if stream is None else int(stream)
    if lib.stamp(buffer.data_ptr(), labels.index(label), finish, stream):
        raise RuntimeError(f"Failed to launch {label} marker")


@contextlib.contextmanager
def span(label, stream=None):
    stamp(label, 0, stream)
    yield
    stamp(label, 1, stream)


def read(cpu, host, flash, graph=False):
    values = {}
    expected = {"model": 1}
    if "PRE" in labels:
        expected.update(dict.fromkeys(BLOCKS, 1))
        expected.update(DiT=4, KO=4, KU=4, KE=4 if flash or graph else 3)
        if flash or graph:
            expected.update(PRE=0, POST=0, KP=2 if graph else 3)
            if set(host) != {"PRE", "POST"}:
                raise ValueError("Missing CPU markers")
        else:
            expected.update(KP_side=2, KE_side=1)
    for label, (begin, elapsed, count, end) in zip(labels, buffer.cpu().tolist(), strict=True):
        if count != expected.get(label, 0):
            raise ValueError(f"{label} recorded {count} spans, expected {expected.get(label, 0)}")
        if count:
            if not 0 < elapsed / 1e6 <= cpu or (count == 1 and elapsed != end - begin):
                raise ValueError(f"Invalid span for {label}")
            values[label] = elapsed / 1e6
    values.update(host)
    values["outside_model"] = cpu - values["model"]
    if "PRE" in labels:
        for side in ("KP", "KE"):
            values[side] += values.pop(side + "_side", 0)
        values["other_model"] = values["model"] - sum(values[k] for k in ("KV", "KT", "DiT"))
        values["outside_pre_post_model"] = values["outside_model"] - values["PRE"] - values["POST"]
        return {k: values[k] for k in ("model", *BLOCKS, "other_model", "outside_model", "outside_pre_post_model")}
    return values


def install_host(rt, parts):
    def wrap(obj, key, label):
        original = getattr(obj, key)

        def timed(*a, **kw):
            begin = time.perf_counter_ns()
            result = original(*a, **kw)
            if label in parts:
                raise ValueError(f"Duplicate {label} marker")
            parts[label] = (time.perf_counter_ns() - begin) / 1e6
            return result

        setattr(obj, key, timed)

    wrap(rt, "_preprocess", "PRE")
    wrap(rt.processor, "decode_action", "POST")


def install_official(model):
    first, last = model.backbone.forward, model.action_head.get_action

    def begin(*a, **kw):
        stamp("model", 0)
        return first(*a, **kw)

    def end(*a, **kw):
        result = last(*a, **kw)
        stamp("model", 1)
        return result

    model.backbone.forward = begin
    model.action_head.get_action = end


# Rewrite only the imported, pinned functions in this process. GPU stamps use
# their launch stream, including raw stream handles supplied by FlashRT.
def rewrite(owner, name, transform):
    original = getattr(owner, name)
    tree = ast.parse(textwrap.dedent(inspect.getsource(original)))
    transform(tree.body[0])
    ns = dict(inspect.unwrap(original).__globals__, _stamp=stamp, _span=span, _owner=owner)
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "super" and not n.args:
            n.args = [ast.Name(id="_owner", ctx=ast.Load()), ast.Name(id="self", ctx=ast.Load())]
    exec(compile(ast.fix_missing_locations(tree), inspect.getsourcefile(original), "exec"), ns)
    setattr(owner, name, ns[name])


def region(label, body, stream="None"):
    item = ast.withitem(context_expr=ast.parse(f"_span({label!r}, {stream})", mode="eval").body)
    return ast.copy_location(ast.With(items=[item], body=body), body[0])


def one(body, text):
    index, = [i for i, stmt in enumerate(body) if text in ast.unparse(stmt)]
    return index


def nested(fn, name):
    node, = [n for n in ast.walk(fn) if isinstance(n, ast.FunctionDef) and n.name == name]
    return node


def ours_startup(fn):
    body = fn.body
    i = one(body, "self.KVp(")
    if "self.KI()" not in ast.unparse(body[i - 2]) or "self.KS()" not in ast.unparse(body[i - 1]):
        raise ValueError("Unexpected runtime startup")
    if "PRE" in labels:
        for label in ("KVp", "KV", "KVm", "KT"):
            j = one(body, f"self.{label}(")
            body[j] = region(label, [body[j]])
        independent = nested(fn, "independent").body
        independent[:] = [region("KP_side", independent[:-1]), region("KE_side", independent[-1:])]
        other = nested(fn, "other").body
        other[-1].body = [region("KP_side", other[-1].body)]
        k = one(body, "self._kv_pending = False")
        body[k + 1:] = [region("KP", body[k + 1:])]
        body[i - 2:i] = [region("PRE", body[i - 2:i])]
        i -= 1
    body.insert(i, ast.parse("_stamp('model', 0)").body[0])


def ours_complete(fn):
    loop, = [stmt for stmt in fn.body if isinstance(stmt, ast.For)]
    j = one(loop.body, "self.KF(")
    loop.body[j] = region("DiT", [loop.body[j]])
    # Step zero reuses KE from the secondary stream.
    i = one(loop.body, "KE_static(self, it)")
    loop.body[i] = ast.parse("""
if it:
    with _span("KE"):
        h, temb, t = KE_static(self, it)
else:
    h, temb, t = self._first_ke
""").body[0]


def ours_output(fn):
    i = one(fn.body, "self.mark('KU')")
    fn.body = [region("KO", fn.body[:i]), region("KU", fn.body[i:])]


def install_ours(runtime):
    rewrite(runtime, "startup", ours_startup)
    if "PRE" in labels:
        import engine.dit.decode as output
        rewrite(runtime, "complete", ours_complete)
        rewrite(output, "KO_KU", ours_output)
    original = runtime.decode

    def decode(self):
        stamp("model", 1)
        if "POST" in labels:
            with span("POST"):
                return original(self)
        return original(self)

    runtime.decode = decode


def flash_visual(fn):
    first = nested(fn, "begin")
    if "PRE" in labels:
        last = nested(fn, "finish")
        first.body = [region("KVp", first.body, "stream")]
        last.body = [region("KVm", last.body, "stream")]
    first.body.insert(0, ast.parse("_stamp('model', 0, stream)").body[0])


def flash_actions(fn):
    if "PRE" in labels:
        for name, label in [("_state_fwd", "KP"), ("_ae_fwd", "KE")]:
            node = nested(fn, name)
            node.body = [region(label, node.body, "s")]
        node = nested(fn, "_post_fwd")
        i = one(node.body, ".euler_step_bf16_out(")
        node.body = [region("KO", node.body[:i], "s"), region("KU", node.body[i:], "s")]
    nested(fn, "_dit_all").body.append(ast.parse("_stamp('model', 1, s)").body[0])


def install_flashrt():
    import frontend
    from flash_rt.frontends.torch.groot_n17_thor import GrootN17TorchFrontendThor as Thor
    rewrite(frontend.CompleteVisual, "_prepare_complete_visual", flash_visual)
    rewrite(Thor, "_capture_kernel_dit_graphs", flash_actions)
    if "PRE" not in labels:
        return
    from flash_rt.models.groot_n17 import pipeline_rtx_fp8_fused as fused, pipeline_rtx_nvfp4 as fp4
    from flash_rt.frontends.torch.groot_n17_rtx_fp4 import GrootN17TorchFrontendRtxFP4 as NVFP4

    def wrap(owner, method, label, stream="stream"):
        def transform(fn):
            fn.body = [region(label, fn.body, stream)]
        rewrite(owner, method, transform)

    wrap(fused, "qwen3vl_vit_forward", "KV")
    wrap(fused, "qwen3vl_llm_forward", "KT")
    wrap(fused, "vlln_vl_self_attn_forward", "KP")
    # Keep the complete attention + FFN PDL chain intact.
    wrap(fp4, "dit_forward_nvfp4", "DiT")
    for cls in (Thor, NVFP4):
        if "_cross_kv_fwd" in vars(cls):
            wrap(cls, "_cross_kv_fwd", "KP", "s")


def graph_steps(fn):
    # The pinned action head first initializes its masks and integration weights.
    step, = [n for n in fn.body if isinstance(n, ast.For)]
    start = one(step.body, "actions = actions + dt * pred_velocity")
    step.body[start:] = [ast.parse("_stamp('KO', 1)").body[0], region("KU", step.body[start:])]
    step.body.insert(0, ast.parse("_stamp('KE', 0)").body[0])
    pos = fn.body.index(step)
    fn.body[:pos] = [region("KP", fn.body[:pos])]


def install_graph_head(head):
    # No per-layer markers. KE ends at the first transformer block and KO
    # starts after the last one, including the DiT final norm and projection.
    def begin(module, args):
        stamp("KE", 1)
        stamp("DiT", 0)

    def end(module, args, result):
        stamp("DiT", 1)
        stamp("KO", 0)

    layers = head.model.transformer_blocks
    if len(layers) != 32 or head.num_inference_timesteps != 4:
        raise ValueError("Expected a 32-layer DiT with four steps")
    rewrite(type(head), "get_action_with_features", graph_steps)
    layers[0].register_forward_pre_hook(begin)
    layers[-1].register_forward_hook(end)
