"""CPU checks for fixed-input replay selection and timing boundaries."""
import json

import pytest

from preview_replay import Recorder, group_requests, layouts, service_calls


def test_record_and_recover_last_post_before_each_decision(tmp_path):
    path = tmp_path / "fixed.json"
    rec = Recorder(path)

    def frame(label):
        return {"messages": [{"content": [{"text": label + " (agentview)"}]}]}

    rec.chat(0, {"tools": ["python"]})
    requests = []
    for turn in range(2, 8):
        rec.chat(turn - .5, frame("POST-ACT CURRENT"))
        rec.chat(turn - .3, frame("CURRENT MID-ACT"))
        rec.chat(turn, frame("POST-ACT CURRENT"))
        rec.preview(turn + .01, {"turn": turn})
        rec.chat(turn + .4, {"tools": ["python"]})
        requests.append({"role": "observer", "start": turn + .001})
    assert not path.exists()
    rec.save()
    assert path.stat().st_mode & 0o077 == 0
    with pytest.raises(FileExistsError):
        rec.save()
    rows = json.loads(path.read_text())
    assert len(rows) == 21
    groups = group_requests(rows)
    assert list(groups) == list(range(1, 7))
    assert groups[3]["post"][0] == 3
    assert service_calls(groups, requests)[3] == requests[1]
    with pytest.raises(ValueError, match="Cannot bind"):
        service_calls(groups, requests + requests)
    with pytest.raises(ValueError, match="Duplicate"):
        group_requests(rows + [rows[-1]])


def test_preview_cap_only_moves_whole_cache_blocks():
    assert layouts(4096) == (3328, 3584, 3840, 4096)
    assert layouts(3072) == (2304, 2560, 2816, 3072)
    with pytest.raises(ValueError):
        layouts(3000)
