"""Recipe projections. Native operators never dequantize operands for GEMM."""
import torch
import torch.nn.functional as F
from engine.common.quantization import fp8_weight, nvfp4, scale_layout


class FP8Linear(torch.nn.Module):
    def __init__(self, linear, activation_scale, backend, weight_scale=None):
        super().__init__()
        self.backend = backend
        w = linear.weight.detach().half().float()
        q, s = fp8_weight(w)
        if weight_scale is not None:
            s = weight_scale
            q = (w / s).clamp(-448, 448).to(torch.float8_e4m3fn)
        self.register_buffer("q", q)
        self.register_buffer("scale", s)
        self.register_buffer(
            "activation_scale", torch.as_tensor(activation_scale, dtype=torch.float32, device=w.device)
        )
        self.register_buffer("bias", None if linear.bias is None else linear.bias.detach().half())

    def forward(self, x):
        from engine.common.fused_projections import fp8_input

        shape = x.shape
        xx = fp8_input(x.reshape(-1, shape[-1]), self.activation_scale)
        out = self.backend.project(
            xx, self.q, self.activation_scale, self.scale, self.bias, x.numel() // shape[-1]
        )
        return out.reshape(*shape[:-1], -1)


class FP4Linear(torch.nn.Module):
    def __init__(self, weight, bias, backend, global_scale=None):
        super().__init__()
        self.backend = backend
        q, s, g = nvfp4(weight.detach().bfloat16(), global_scale, weight=True)
        self.register_buffer("q", q)
        self.register_buffer("scales", scale_layout(s))
        self.register_buffer("global_scale", g)
        self.register_buffer("bias", None if bias is None else bias.detach().half().bfloat16())

    def forward(self, x, activation_global=None):
        shape = x.shape
        m = x.numel() // shape[-1]
        xx = x.reshape(m, -1)
        from engine.common.fused_quantization import activation_padded_layout

        q, s, g = activation_padded_layout(xx, activation_global)

        out = self.backend.project4(q, self.q, s, self.scales, g, self.global_scale, self.bias, m)
        return out.reshape(*shape[:-1], -1)

    def project_bf16(self, x, residual):
        m = x.numel() // x.shape[-1]
        from engine.common.fused_quantization import activation_padded_layout

        q, s, g = activation_padded_layout(x.reshape(m, -1), self.backend.unit_scale)
        return self.backend.project4(
            q, self.q, s, self.scales, g, self.global_scale, self.bias, m, residual=residual
        ).reshape(*residual.shape)


def qdq_weight(linear, bf16=False):
    q, s = fp8_weight(linear.weight.detach())
    w = q.float() * s
    if bf16:
        w = w.bfloat16()
    b = None if linear.bias is None else linear.bias.detach().half()
    if b is not None:
        b = b.bfloat16() if bf16 else b.float()
    return w, b


def layernorm_fp32(x, module):
    return F.layer_norm(
        x.float(),
        module.normalized_shape,
        None if module.weight is None else module.weight.float(),
        None if module.bias is None else module.bias.float(),
        module.eps,
    )
