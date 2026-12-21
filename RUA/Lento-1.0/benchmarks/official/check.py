"""Verify an evaluation folder against the official E2E launcher."""

from pathlib import Path
import sys

if __package__:
    from .profiling.outcome import check
else:
    from profiling.outcome import check


if __name__ == "__main__":
    check(Path(sys.argv[1]))
