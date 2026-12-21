# Copyright 2026 The RUAInfer Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Import and fail-fast checks for the fixed tabletop CUDA session."""

import subprocess
import sys

import pytest

from ruainfer.models.ultrafast.graphs import Engine


def test_imports_without_model_runtime():
    """The graph, vision and language modules can be inspected on a CPU host."""
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from ruainfer.models.ultrafast import draft, fused, graphs, grounder, handoff, lento
assert not {'torch', 'vllm', 'transformers', 'triton'}.intersection(sys.modules)
""",
        ],
        check=True,
    )


@pytest.mark.parametrize(("length", "limit"), [(12, 0), (12, 25), (511, 2)])
def test_invalid_lengths_do_not_launch(length, limit):
    """Reject invalid requests before touching pinned storage or graph handles."""
    session = Engine.__new__(Engine)
    session.poisoned = False
    session.context = 512
    session.capacity = 24
    with pytest.raises(ValueError):
        session.run("planner", length, limit)


def test_failed_collective_cannot_reuse_arenas():
    """A timed-out rendezvous leaves unsynchronized rank-local state."""
    session = Engine.__new__(Engine)
    session.poisoned = True
    with pytest.raises(RuntimeError, match="Reload"):
        session.run("observer", 289, 24)


@pytest.mark.parametrize("count", [1, 2, 4])
def test_camera_rope_continuation(count):
    """Each merged 16x16 view consumes 16 positions including interleaved text."""
    torch = pytest.importorskip("torch")
    from ruainfer.models.ultrafast.lento import _positions

    starts = [3 + 262 * i for i in range(count)]
    patches = torch.cat([torch.arange(256) + start for start in starts])
    context = starts[-1] + 271
    pos = _positions(patches, context)
    for i, start in enumerate(starts):
        base = start - 240 * i
        assert pos[:, start - 1].tolist() == [base - 1] * 3
        assert pos[:, start + 17].tolist() == [base, base + 1, base + 1]
        assert pos[:, start + 255].tolist() == [base, base + 15, base + 15]
        assert pos[:, start + 256].tolist() == [base + 16] * 3
    assert pos[:, -1].tolist() == [context - 1 - count * 240] * 3


def test_invalid_camera_layout():
    """A split camera grid would corrupt the following text positions."""
    torch = pytest.importorskip("torch")
    from ruainfer.models.ultrafast.lento import _positions

    patch = torch.arange(256)
    patch[-1] += 1
    with pytest.raises(ValueError, match="contiguous"):
        _positions(patch, 512)


def test_reject_unsuitable_draft_arena():
    """Verification reads through the last possible seven rejected candidates."""
    from types import SimpleNamespace

    import numpy as np

    session = Engine.__new__(Engine)
    session.poisoned = False
    session.context = 512
    session.capacity = 24
    session.control = np.zeros(32, dtype=np.int32)
    session.eos = (1, 2)
    session.ranks = [SimpleNamespace(graphs={8: True})]
    with pytest.raises(ValueError, match="spare KV"):
        session.run("planner", 482, 24, speculate=True)
    with pytest.raises(ValueError, match="host control"):
        session.run("planner", 480, 24, host=True, chain=True)


def test_query_token_map():
    """Only shared pieces can cross the two tokenizers."""
    from ruainfer.models.ultrafast.handoff import _map_vocab

    class Source:
        def get_vocab(self):
            return {"lid": 1, "Ġcan": 2, '"': 3, "123": 4, "absent": 5}

    class Dest:
        def get_vocab(self):
            return {"lid": 10, "Ġlid": 11, "Ġcan": 12, '"': 13, "123": 14}

    mapping = _map_vocab(Source(), Dest())
    assert mapping[1:3].tolist() == [[10, 11], [12, -1]]
    assert (mapping[3:6] == -1).all()


def test_cached_projection_preserves_full_shape(monkeypatch):
    """Only the projection uses padded rows. Downstream layers see valid rows."""
    torch = pytest.importorskip("torch")
    from torch.nn import functional as F

    from ruainfer.models.ultrafast.lento import _project

    seen = []
    original = F.linear

    def record(x, w):
        seen.append(x.shape[0])
        return original(x, w)

    monkeypatch.setattr(F, "linear", record)
    x = torch.arange(60, dtype=torch.float32).view(15, 4)
    w = torch.arange(12, dtype=torch.float32).view(3, 4)
    y = _project(x, w, 0)
    prefix = _project(x[:9], w, 15)
    suffix = _project(x[9:], w, 15)
    assert seen == [15, 15, 15]
    assert torch.equal(y, torch.cat((prefix, suffix)))


def test_stale_reference_before_launch():
    """An epoch mismatch must stop Observer before it touches staging buffers."""
    import threading

    import numpy as np

    pytest.importorskip("torch")
    from ruainfer.models.ultrafast.lento import Lento

    session = Lento.__new__(Lento)
    session.epoch = 3
    session.reference_valid = True
    session.lock = threading.RLock()
    with pytest.raises(ValueError, match="Stale"):
        session.observe(np.zeros((2, 512, 512, 3), dtype=np.uint8), 2)


def test_fused_layout_guards():
    """Incompatible model layouts must fail before entering the CUDA driver."""
    torch = pytest.importorskip("torch")
    from ruainfer.models.ultrafast.draft import _conv
    from ruainfer.models.ultrafast.fused import residual_norm, rotary_norm, swiglu

    x = torch.zeros(8, 5120, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="RMSNorm"):
        residual_norm(None, x, x[0])
    with pytest.raises(ValueError, match="SwiGLU"):
        swiglu(None, x, x[:, :-1])
    with pytest.raises(ValueError, match="Q/K"):
        rotary_norm(None, x, x, x[0], x[0], (x, x))
    with pytest.raises(ValueError, match="convolution"):
        _conv(None, x, torch.zeros(8, 2, 320), x[:2])


def test_tp8_norm_guard():
    """Reject a narrow residual before the fused kernel can touch peer mail."""
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    from ruainfer.models.ultrafast.fused import exchange_norm

    x = torch.zeros(8, 5120, dtype=torch.bfloat16)
    rank = SimpleNamespace(capturing=True)
    with pytest.raises(ValueError, match="TP8"):
        exchange_norm(rank, x, torch.ones(5120), x[:-1])


def test_chunk_prefix_alignment():
    """Prevent a prefix cut inside the first GDN block."""
    import threading

    torch = pytest.importorskip("torch")
    from ruainfer.models.ultrafast.lento import Lento

    session = Lento.__new__(Lento)
    session.lock = threading.RLock()
    session.roots = {"planner": [{"patch": torch.tensor([31])}]}
    with pytest.raises(ValueError, match="prefix"):
        session.cache_text("planner", block=1)


def test_native_submission_failure():
    """A failed native enqueue must invalidate the engine before propagating."""
    from types import SimpleNamespace

    import numpy as np

    from ruainfer.models.ultrafast.graphs import _Submission

    def check(rc):
        raise RuntimeError(f"CUDA {rc}")

    rank = SimpleNamespace(
        cpu=np.ones(32, dtype=np.int32),
        lib=SimpleNamespace(submit_tp8=lambda *_: 11),
        check=check,
    )
    engine = SimpleNamespace(
        ranks=[rank],
        header=SimpleNamespace(data_ptr=lambda: 0),
        control=np.ones(32, dtype=np.int32),
        poisoned=False,
    )
    plan = _Submission.__new__(_Submission)
    plan.lanes = plan.uploaded = plan.continuation = None
    plan.consumer = 6
    plan.side = object()
    with pytest.raises(RuntimeError, match="CUDA 11"):
        plan.submit(engine)
    assert engine.poisoned and not rank.cpu.any()
    assert engine.control[31] == 0


def test_schedule_modes():
    """Switching between control and overlapped replay restores the right path."""
    import threading
    from types import SimpleNamespace

    pytest.importorskip("torch")
    from ruainfer.models.ultrafast.handoff import Approach

    a = Approach.__new__(Approach)
    a.model = SimpleNamespace(lock=threading.RLock())
    a.g = SimpleNamespace(lock=threading.RLock())
    a.rank = SimpleNamespace(graphs={"prefix": object(), "joined": object()})
    for mode in ("overlap", "original", "parallel", "batched", "overlap"):
        a.schedule(mode)
        assert a.model.batched == (mode != "original")
        assert a.model.parallel_planner == (mode in ("parallel", "overlap"))
        assert a.model.side is (a.rank if mode == "overlap" else None)
    with pytest.raises(ValueError, match="schedule"):
        a.schedule("invalid")


def test_prefix_context_policy():
    """Auto-budget only the profiled GPU and allow explicit choices elsewhere."""
    from types import SimpleNamespace

    from ruainfer.models.ultrafast.handoff import _prefix_context

    props = SimpleNamespace(name="NVIDIA A800-SXM4-80GB", multi_processor_count=108)
    cuda = SimpleNamespace(
        get_device_properties=lambda _: props,
        GreenContext=SimpleNamespace(create=lambda **kw: kw),
    )
    assert _prefix_context(cuda, 6, None) == ({"device_id": 6, "num_sms": 40}, 40)
    props.multi_processor_count = 54
    assert _prefix_context(cuda, 6, None) == (None, 0)
    assert _prefix_context(cuda, 6, 32) == ({"device_id": 6, "num_sms": 32}, 32)
    assert _prefix_context(cuda, 6, 0) == (None, 0)
    for bad in (-1, True, 1.2):
        with pytest.raises(ValueError, match="prefix_sms"):
            _prefix_context(cuda, 6, bad)
    props.multi_processor_count = 108
    del cuda.GreenContext
    with pytest.warns(UserWarning, match="unrestricted"):
        assert _prefix_context(cuda, 6, None) == (None, 0)
    with pytest.raises(RuntimeError, match="requested"):
        _prefix_context(cuda, 6, 32)


def test_capture_stream_restore():
    """Restore the native and PyTorch streams even when graph capture fails."""
    from types import SimpleNamespace

    from ruainfer.models.ultrafast.graphs import Rank

    rank = Rank.__new__(Rank)
    original = rank.stream = SimpleNamespace(synchronize=lambda: None)
    rank.handle = 13
    limited = SimpleNamespace(cuda_stream=435)
    with pytest.raises(RuntimeError, match="abort"), rank._capture_stream(limited):
        assert rank.stream is limited
        assert rank.handle.value == limited.cuda_stream
        raise RuntimeError("abort")
    assert rank.stream is original
    assert rank.handle == 13


def test_limited_schedule_switch():
    """Bind each prefix once and share only the unrestricted continuation."""
    import threading
    from types import SimpleNamespace

    pytest.importorskip("torch")
    from ruainfer.models.ultrafast.handoff import Approach

    captured = []

    def capture(key, _fn, width, *, stream=None):
        captured.append((key, width, stream))
        a.rank.graphs[key] = object()

    a = Approach.__new__(Approach)
    a.model = SimpleNamespace(lock=threading.RLock())
    a.g = SimpleNamespace(lock=threading.RLock())
    a.rank = SimpleNamespace(graphs={}, capture=capture)
    a.prefix_context = None
    with pytest.raises(ValueError, match="context"):
        a.schedule("limited")
    a.prefix_context = SimpleNamespace(Stream=lambda: 42)
    for mode, key in (
        ("limited", "limited"),
        ("overlap", "prefix"),
        ("parallel", None),
        ("limited", "limited"),
    ):
        a.schedule(mode)
        assert a.model.side_key == key
        assert a.model.side is (a.rank if key else None)
    assert captured == [
        ("limited", None, 42),
        ("joined", 0, None),
        ("prefix", None, None),
    ]
