"""Build interleaved M-RoPE in the existing input buffers, before graph submission."""
import torch


class Layout:
    def __init__(self, patch, side, context, pad=0):
        # Input tokenization and validation already happen on the host. Only the
        # camera offsets are needed on the device. Never read back a CUDA tensor.
        if patch.device.type != "cpu" or patch.ndim != 1 or side < 1:
            raise ValueError("Expected host image patch positions")
        self.pad = int(pad)
        self.context = int(context)
        self.side = side
        count = side * side
        if not (0 <= self.pad < self.context) or patch.numel() % count:
            raise ValueError("Invalid padding or partial image")
        starts = []
        lower = self.pad
        for block in patch.view(-1, count):
            start = int(block[0])
            end = start + count
            if start < lower or end > context or not torch.equal(
                block, torch.arange(start, end, dtype=patch.dtype, device="cpu")
            ):
                raise ValueError("Bad or overlapping image grid")
            starts.append(start)
            lower = end
        self.starts = tuple(starts)


class LocalRoPE:
    """One immutable BF16 text table and one small index workspace per rank/role."""
    def __init__(self, table, context, side, device):
        self.context = context
        self.side = side
        # Preserve the checkpoint's already-rounded sine and cosine values.
        half = table[:, :context, :].to(device=device, dtype=torch.bfloat16)
        assert tuple(half.shape) == (2, context, 32)
        self.text = torch.cat((half, half), dim=-1)
        offsets = torch.arange(side**2, device=device)
        axes = torch.stack((torch.zeros_like(offsets), offsets // side, offsets % side), dim=1)
        # First interleave T,H,W up to dimension 32, then duplicate it.
        self.grid = axes.repeat(1, 11)[:, :32].repeat(1, 2)
        self.index = torch.empty_like(self.grid)

    def stage(self, target, spec):
        assert target.shape == (2, 1, self.context, 64)
        assert target.device == self.text.device and target.dtype == self.text.dtype
        assert target.is_contiguous() and self.side == spec.side and self.context == spec.context
        n = self.side * self.side
        dst = target[:, 0]
        cursor = shift = spec.pad
        if cursor:
            dst[:, :cursor].copy_(self.text[:, :1].expand(-1, cursor, -1))
        for start in spec.starts:
            if cursor < start:
                dst[:, cursor:start].copy_(self.text[:, cursor-shift:start-shift])
            torch.add(self.grid, start-shift, out=self.index)
            torch.gather(self.text, 1, self.index[None].expand(2, -1, -1),
                         out=dst[:, start:start+n])
            cursor = start + n
            shift += n - self.side
        if cursor < self.context:
            dst[:, cursor:].copy_(self.text[:, cursor-shift:self.context-shift])


def prepare(model, side):
    # Observer and Planner can overlap. Do not share writable scratch or streams.
    for rank in model.ranks:
        with rank.active():
            rank.local_mrope = LocalRoPE(model.rotary.table, model.context, side, rank.device)
