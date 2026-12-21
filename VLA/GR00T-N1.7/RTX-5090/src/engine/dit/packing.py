import torch


def prepare(linear):
    if hasattr(linear, "mega_q"):
        return
    n = linear.q.shape[0]
    k = linear.q.shape[1] * 2
    c = k // 16
    rr = (n + 127) // 128 * 128
    cc = (c + 3) // 4 * 4
    logical = (
        linear.scales.reshape(rr // 128, cc // 4, 32, 4, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .reshape(rr, cc)[:n, :c]
    )
    linear.register_buffer("mega_q", linear.q.reshape(n, k // 64, 32).permute(1, 0, 2).contiguous())
    linear.register_buffer("mega_s", logical.reshape(n, k // 64, 4).permute(1, 0, 2).contiguous())


def prepare_output(linear):
    if hasattr(linear, "attention_o_q"):
        return
    n = linear.q.shape[0]
    k = linear.q.shape[1] * 2
    assert (n, k) == (1536, 1536)
    logical = (
        linear.scales.reshape(n // 128, 24, 32, 4, 4).permute(0, 3, 2, 1, 4).contiguous().reshape(n, 96)
    )
    q = torch.zeros((32, n, 32), device=linear.q.device, dtype=torch.uint8)
    s = torch.zeros((32, n, 4), device=linear.q.device, dtype=torch.uint8)
    q[:, :, :24] = linear.q.reshape(n, 32, 24).permute(1, 0, 2)
    s[:, :, :3] = logical.view(torch.uint8).reshape(n, 32, 3).permute(1, 0, 2)
    linear.register_buffer("attention_o_q", q)
    linear.register_buffer("attention_o_s", s)


def prepare_cross(qlinear, olinear):
    prepare(qlinear)
    prepare_output(olinear)
    assert qlinear.q.shape == (1536, 768) and qlinear.bias is not None
