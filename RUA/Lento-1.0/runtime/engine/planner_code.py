"""Parse the single Python tool call used by the LIBERO planner."""

import re

_PYTHON_CALL = re.compile(
    r"<function=python>\s*<parameter=code>(.*?)</parameter>\s*</function>",
    re.DOTALL,
)


def planner_code(answer: str) -> str | None:
    """Preserve argument whitespace when the cell is fed back on the next turn."""
    if answer.count("<function=") != 1:
        return None
    match = _PYTHON_CALL.search(answer)
    if not match:
        return None
    # Qwen3 uses one framing newline at each end of the parameter. An
    # additional newline belongs to the Python source and its history.
    return match[1].removeprefix("\n").removesuffix("\n")
