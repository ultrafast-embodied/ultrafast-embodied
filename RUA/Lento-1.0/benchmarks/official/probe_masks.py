"""Reproduce mask transport behavior with 24 synthetic masks and the original gateway."""

import numpy as np
from ruainfer.core.roles import ModelRole
from ruainfer.core.config import ModelConfig
from ruainfer.gateways.segmenter import SegmenterGateway
from rpent.inference.clients import SegmenterClient


class Segmenter:
    role = ModelRole.SEGMENTER
    config = ModelConfig(role=role, model_id="cpu-test", engine="mock")

    def health(self):
        return dict(ok=True, loaded=True)

    def perceive(self, oid, frames):
        regions = []
        for index in range(24):
            mask = np.zeros((512, 512), dtype=bool)
            mask[index : index + 1, :] = True
            regions.append(dict(valid_mask=mask, score=1.0, label={"category": "test"}))
        return dict(frames=[regions], observation_id=oid)


if __name__ == "__main__":
    for enable in (True, False):
        with SegmenterGateway(
            Segmenter(), host="127.0.0.1", port=0, enable_shm_responses=enable
        ) as srv:
            c = SegmenterClient(srv.url)
            try:
                out = c.perceive(
                    "test",
                    [
                        dict(
                            camera="agentview",
                            rgb=np.zeros((512, 512, 3), dtype=np.uint8),
                        )
                    ],
                )
                got = [int(np.nonzero(x.valid_mask)[0][0]) for x in out.frames[0]]
                print(
                    "shm", enable, "unique", len(set(got)), "indices", got, flush=True
                )
            finally:
                c.close()
