"""GR00T N1.7 inference for LIBERO on RTX 5090."""
from pathlib import Path

# Unified layout: keep native libraries local and read versioned configuration.
LIB_DIR = Path(__file__).resolve().parent / "lib"
CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"
from .runtime import Runtime

__all__ = ["Runtime"]
