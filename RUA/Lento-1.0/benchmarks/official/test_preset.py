"""Verify the official serving preset can only change weight locations."""

from pathlib import Path

import pytest
import yaml

from preset import PRESET, WEIGHTS, check, service_config


def test_only_checkpoints_may_change(tmp_path: Path):
    cfg = yaml.safe_load(PRESET.read_text())
    ep = cfg["endpoints"]
    opts = ep["fastseg"]["options"]
    assert ep["qwen27b"]["max_num_batched_tokens"] == 32768
    assert opts["reject_margin"] == 0.02 and not opts["include_unknown"]
    assert opts["max_regions_per_frame"] == 12
    for field in WEIGHTS:
        obj = ep
        *parts, key = field.split(".")
        for part in parts:
            obj = obj[part]
        obj[key] = str(tmp_path)
    local = tmp_path / "a800.yaml"
    local.write_text(yaml.safe_dump(cfg))
    check(local)
    media = tmp_path / "media"
    media.mkdir()
    server = tmp_path / "server.yaml"
    service_config(local, media, server)
    expected = yaml.safe_load(local.read_text())
    expected["endpoints"]["qwen27b"]["args"]["allowed_local_media_path"] = str(media)
    assert yaml.safe_load(server.read_text()) == expected
    assert yaml.safe_load(local.read_text()) == cfg
    opts.pop("negative_prompts")
    local.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="differs"):
        check(local)
