"""Keep Python wrappers separate from identically named native libraries."""
import os
from pathlib import Path

SOURCE = Path(__file__).resolve().parent
LIB = Path(os.getenv("LENTO_A800_LIB", SOURCE.parents[1] / ".vla/current/a800"))
