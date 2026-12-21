"""Optional, symmetric Planner input normalization for paired diagnostic runs."""

from collections.abc import Mapping
from functools import wraps

# Wall times vary between identical actions. Timeouts and budgets are policy inputs.
WALL_TIMES = frozenset({"elapsed_s", "molmo_s"})
POSITIONS_M = frozenset(
    {"world_xyz", "target_xyz", "xyz", "final_eef_pos", "world_contact_xyz",
     "eef_position_world_m", "gripper_qpos_m"}
)
DECIMALS = 6


def model_context(value, key=None):
    """Project only the model-facing copy. Never change controller or archive data."""
    if isinstance(value, Mapping):
        return {k: model_context(v, k) for k, v in value.items() if k not in WALL_TIMES}
    if isinstance(value, (tuple, list)):
        return [model_context(v, key) for v in value]
    if key in POSITIONS_M and isinstance(value, float):
        return round(value, DECIMALS) or 0.0  # canonicalize negative zero
    return value


def install():
    """Apply before budget estimation to preview, final requests and retries alike."""
    from rpent.stateless import history

    render = history._render_turn_text
    if getattr(render, "_aligned_feedback", False):
        return

    @wraps(render)
    def aligned(context, **kwargs):
        return render(model_context(context), **kwargs)

    aligned._aligned_feedback = True
    history._render_turn_text = aligned
