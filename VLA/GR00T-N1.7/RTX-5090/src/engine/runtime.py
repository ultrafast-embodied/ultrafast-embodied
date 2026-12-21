"""LIBERO fixed-shape block runtime, device graph sequencing."""
import os
import ctypes as C
import numpy as np
import torch

# Unified layout: resolve the processor and native libraries via the package.
from engine import LIB_DIR
from engine.graph import Driver
from engine.blocks import Blocks


def load_model(checkpoint):
    from gr00t.model.modules.qwen3_backbone import Qwen3Backbone
    import gr00t.model.gr00t_n1d7.gr00t_n1d7 as module
    from gr00t.configs.model.gr00t_n1d7 import Gr00tN1d7Config

    c = Gr00tN1d7Config.from_pretrained(checkpoint)
    c.use_flash_attention = False
    c.model_name = os.environ["GR00T_COSMOS_PATH"]
    old = module.get_backbone_cls
    module.get_backbone_cls = lambda config: Qwen3Backbone
    try:
        m = module.Gr00tN1d7.from_pretrained(checkpoint, config=c, torch_dtype=torch.bfloat16)
    finally:
        module.get_backbone_cls = old
    return m.eval().cuda().bfloat16().requires_grad_(False)


class Runtime(Blocks):
    """One fixed LIBERO prompt. Reuse sequentially for new images, states and noise."""

    @torch.no_grad()
    def __init__(self, checkpoint, image_size, prompt):
        if tuple(image_size) != (256, 256):
            raise ValueError("LIBERO requires 256x256 RGB images")
        from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor
        from gr00t.data.embodiment_tags import EmbodimentTag

        self.tag = EmbodimentTag.LIBERO_PANDA
        self.processor = Gr00tN1d7Processor.from_pretrained(
            checkpoint, model_name=os.environ["GR00T_COSMOS_PATH"]
        )
        self.processor.eval()
        self.mod = self.processor.modality_configs[self.tag.value]
        self.params = self.processor.state_action_processor.norm_params[self.tag.value]
        self.keys = self.mod["state"].modality_keys
        self.dims = [int(self.params["state"][k]["dim"]) for k in self.keys]
        o = {
            f"video.{k}": np.zeros((1, 1, 256, 256, 3), np.uint8)
            for k in self.mod["video"].modality_keys
        }
        o.update({f"state.{k}": np.zeros((1, 1, d), np.float32) for k, d in zip(self.keys, self.dims)})
        o[self.mod["language"].modality_keys[0]] = [prompt]
        x = self.processor.process_observation(o, self.tag)
        length = x["input_ids"].shape[1]
        if not 128 < length <= 160 or x["input_ids"].numel() != length:
            raise ValueError(
                f"Expected batch 1 and 129 to 160 multimodal tokens, got {tuple(x['input_ids'].shape)}"
            )
        self.fixed = {k: v.cuda() for k, v in x.items()}
        self.model = load_model(checkpoint)
        self.v = self.model.backbone.model.visual
        self.l = self.model.backbone.model.language_model
        self.a = self.model.action_head
        self.image_bytes = 2 * 256 * 256 * 3
        self.state_bytes = sum(self.dims) * 4
        self.request = torch.zeros(
            self.image_bytes + self.state_bytes + 40 * 132 * 2, dtype=torch.uint8, device="cuda"
        )
        self.host_request = torch.empty_like(self.request, device="cpu", pin_memory=True)
        self.raw = self.request[: self.image_bytes].view(2, 256, 256, 3)
        self.raw_state = (
            self.request[self.image_bytes : self.image_bytes + self.state_bytes]
            .view(torch.float32)
            .view(1, 1, -1)
        )
        self.noise = (
            self.request[self.image_bytes + self.state_bytes :].view(torch.bfloat16).view(1, 40, 132)
        )
        self.actions = torch.empty_like(self.noise)
        self.step = torch.zeros(1, dtype=torch.int32, device="cuda")
        self.trace = torch.empty((4, 1, 40, 132), dtype=torch.bfloat16, device="cuda")
        self.times = torch.empty(4, dtype=torch.int64, device="cuda")
        self.driver = Driver()
        self.block_log = []
        self._deep_stream = torch.cuda.Stream()
        self._step_ids = torch.arange(4, device="cuda", dtype=torch.int64) * 250
        self.prepare_constants()
        self.cpu_out = torch.empty(
            (1, len(self.mod["action"].delta_indices), len(self.amin)),
            dtype=torch.float64,
            pin_memory=True,
        )
        self.complete()
        torch.cuda.synchronize()
        self.graphs = []
        self.block_log = []
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(graph):
            self.complete()
        self.graphs.append(graph)
        self.driver.build(self.graphs)
        assert self.decoded is self.cpu_out
        self._host_np = self.host_request.numpy()
        self._decoded_np = self.cpu_out.numpy()
        self._request_lib = C.CDLL(str(LIB_DIR / "request_io.so"))
        self._request_lib.request_error.argtypes = [C.c_int]
        self._request_lib.request_error.restype = C.c_char_p
        self._io_args = (
            self.request.data_ptr(),
            self.host_request.data_ptr(),
            self.request.numel(),
            self.cpu_out.data_ptr(),
            self.decoded.data_ptr(),
            self.decoded.numel() * self.decoded.element_size(),
        )
        from engine.lib.request_pack import pack

        self._pack = pack
        self._in_fields = tuple(
            [("video." + k, 0) for k in self.mod["video"].modality_keys]
            + [("state." + k, d) for k, d in zip(self.keys, self.dims)]
        )
        self._obs_dest = self._host_np[: self.image_bytes + self.state_bytes]
        self._out_fields = []
        offset = 0
        for k in self.mod["action"].modality_keys:
            d = int(self.params["action"][k]["dim"])
            self._out_fields.append((k, self._decoded_np[..., offset : offset + d]))
            offset += d
        self.infer(o, torch.zeros((1, 40, 132), dtype=torch.bfloat16))

    def mark(self, name):
        count = self.driver.lib.capture_count(torch.cuda.current_stream().cuda_stream)
        if count >= 0:
            self.block_log.append((name, count))

    def startup(self):
        def independent():
            from engine.dit.encode import KE_static

            self.actions.copy_(self.noise)
            self.step.fill_(0)
            self.sf = self.a.state_encoder(state, self.eid)
            self._first_ke = KE_static(self, 0)

        pixels = self.KI()
        state = self.KS()
        h = self.KVp(pixels)
        ds = []
        self._deep_inputs = []
        for j, b in enumerate(self.v.blocks):
            h, deep = self.KV(j, h)
            if deep is not None:
                ds.append(deep)
            if j == 16:
                if torch.cuda.is_current_stream_capturing():
                    self._deep_stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(self._deep_stream):
                        independent()
                else:
                    independent()
        h = self.KVm(h)
        torch.cuda.current_stream().wait_stream(self._deep_stream)
        self._deep_inputs.clear()
        for j, b in enumerate(self.l.layers):
            h = self.KT(j, h, ds[j] if j < len(ds) else None)
        self.backbone = h
        self._kv_pending = False
        if torch.cuda.is_current_stream_capturing():
            from engine.conditioning.cross_kv import project

            self.mark("KP")
            self.vl = self.a.vl_self_attention(self.a.vlln(h.half())).bfloat16()
            args = self.qdit, self.vl
            packs = self.qdit.cross_packed
            self.qdit.kv = {}

            def other(key):
                self._deep_stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(self._deep_stream):
                    self.qdit.kv.update(project(*args, {key: packs[key]}))

            def main(key):
                self.qdit.kv.update(project(*args, {key: packs[key]}))

            other(2)
            main(0)
            self._kv_pending = True
        else:
            self.KP(h, state)

    def complete(self):
        self.startup()
        from engine.dit.encode import KE_static
        from engine.dit.decode import KO_KU

        for it in range(4):
            self.mark("KE")
            h, temb, t = KE_static(self, it) if it else self._first_ke
            for j in range(len(self.a.model.transformer_blocks)):
                if self._kv_pending and it == 0 and j == 2:
                    torch.cuda.current_stream().wait_stream(self._deep_stream)
                h = self.KF(j, self.KA(j, h, temb))
            KO_KU(self, h, t, it)
        self.decode()

    def decode(self):
        self.KD()

    def infer(self, observation, initial_noise):
        if not (
            initial_noise.device.type == "cpu"
            and initial_noise.dtype == torch.bfloat16
            and tuple(initial_noise.shape) == (1, 40, 132)
        ):
            raise ValueError("Expected CPU bfloat16 noise [1, 40, 132]")
        noise = initial_noise.contiguous()
        error = self._pack(
            observation,
            self._in_fields,
            self._obs_dest,
            noise.data_ptr(),
            self.driver.execs[0],
            torch.cuda.current_stream().cuda_stream,
            *self._io_args,
        )
        if error:
            raise RuntimeError(self._request_lib.request_error(error).decode())
        return {k: v.copy() for k, v in self._out_fields}

    def close(self):
        if not self.__dict__:
            return
        torch.cuda.synchronize()
        self.driver.close()
        self.__dict__.clear()
