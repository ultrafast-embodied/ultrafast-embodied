"""Camera pointing helpers shared by Lento and Molmo."""

import re
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def pixel(answer):
    m = re.fullmatch(r'\s*<points? coords="1 1 (\d{1,4}) (\d{1,4})">\s*', answer)
    if m is None:
        raise ValueError(answer)
    xy = np.rint(np.array(m.groups(), float) * 0.512).astype(int)
    if (xy < 0).any() or (xy >= 512).any():
        raise ValueError(answer)
    return xy.tolist()


def ground_prompt(query):
    return (
        "Point to ONE visible surface point matching this localization request: "
        + query.strip()
        + " Select the requested part/region, not merely the object's visual center. "
        "The point is a depth-measurement anchor, NOT a final gripper pose or an "
        "empty-space waypoint. Do not add approach or height offsets. Do not "
        "substitute the rim, another object, or the robot for a hidden target. "
        "If the requested surface cannot be identified, return no point. "
        "Return one point only, or none. Do not claim collision safety."
    )
