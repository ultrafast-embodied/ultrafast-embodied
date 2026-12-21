"""CPU checks for A800 graph dispatch. No checkpoints or CUDA imports needed."""

import runpy
from itertools import accumulate
from pathlib import Path
from types import SimpleNamespace

from prefill.policy import reduction_bounds, schedule, supported, tile_sizes


def test_role_and_geometry():
    for n in range(1024, 20481, 1024):
        assert supported(("rolling", n), False)
    for n in (3328, 3584, 3840, 4096):
        assert supported(("text", n), False)
    for n in (1536, 1792, 2048, 2304, 2560, 2816, 3072, 4096, 8192):
        assert supported(("turn", n, 4), True)
    for key in (("rolling", 4096), ("text", 4096), ("turn", 4096, 2)):
        assert not supported(key, True)
    for key in (
        1,
        "query",
        (),
        ("turn", 4096, 4),
        ("text", 2048),
        ("rolling", 256),
        ("rolling", 1025),
        ("rolling", 57088),
    ):
        assert not supported(key, False)


def test_selected_plans():
    for n, tile, red in (
        (1024, 512, "lpeer21"),
        (4096, 768, "lpeer22"),
        (8192, 1536, "lpeer21"),
    ):
        cfg = schedule(n, False)
        assert (cfg["tile"], cfg["red"]) == (tile, red)
    assert schedule(40960, False)["pack"] == "UDO"
    assert schedule(41216, False)["pack"] == "U"
    assert schedule(4864, False)["fa"] == schedule(6912, False)["fa"] == 0
    assert schedule(7168, False)["fa"] == 3
    assert "fa" not in schedule(4096, True)
    assert tile_sizes(4096, 768) == [768] * 4 + [1024]
    assert tile_sizes(8192, 1536) == [2048] + [1536] * 4


def test_all_partitions_cover_each_row_once():
    for n in range(512, 56833, 256):
        assert supported(("rolling", n), False)
        tile = schedule(n, False)["tile"]
        starts = list(accumulate(tile_sizes(n, tile), initial=0))
        proj, down = reduction_bounds(starts, tile)
        for bounds in (starts, proj, down):
            assert (bounds[0], bounds[-1]) == (0, n)
            assert len(bounds) == len(starts)
            assert all(a < b and b % 64 == 0 for a, b in zip(bounds, bounds[1:]))
        assert proj[1] == starts[1]
        assert down[-2] == starts[-2]


def test_engine_dispatch_and_fallback():
    source = (
        Path(__file__).resolve().parents[2] / "runtime/RUAInfer/ruainfer/models/ultrafast"
    )
    engine = runpy.run_path(str(source / "graphs.py"))["Engine"]
    records = []
    rank = SimpleNamespace(capture=lambda key, fn, index: fn())
    model = SimpleNamespace(
        ranks=[rank],
        submissions={"old": None},
        roots={},
        _forward=lambda r, data: records.append("upstream"),
    )
    key = ("rolling", 4096)
    engine.prepare(model, key, id, model._forward)
    model.prefill_backend = SimpleNamespace(
        supports=lambda m, k: supported(k, False),
        capture=lambda m, k, arenas: records.append(("optimized", k, arenas)),
    )
    arenas = engine.prepare(model, key, id, model._forward)
    assert model.roots[key] is arenas and arenas == [id(rank)]
    assert not model.submissions
    engine.prepare(model, ("rolling", 257), id, model._forward)
    engine.prepare(model, key, id, lambda r, data: records.append("other"))
    assert records == ["upstream", ("optimized", key, arenas), "upstream", "other"]
