import torch


def prepare(qdit):
    groups = {}
    for group in (0, 2):
        names = [(j, name) for j in range(group, 32, 4) for name in ("k", "v")]
        linears = [qdit.layers[j][name] for j, name in names]
        n = linears[0].q.shape[0]
        assert n % 128 == 0 and all(l.q.shape == linears[0].q.shape for l in linears)
        assert all(torch.equal(l.global_scale, linears[0].global_scale) for l in linears)
        assert all((l.bias is None) == (linears[0].bias is None) for l in linears)
        groups[group] = dict(
            names=names,
            n=n,
            q=torch.cat([l.q for l in linears]),
            scales=torch.cat([l.scales for l in linears]),
            global_scale=linears[0].global_scale,
            bias=None if linears[0].bias is None else torch.cat([l.bias for l in linears]),
        )
    return groups
