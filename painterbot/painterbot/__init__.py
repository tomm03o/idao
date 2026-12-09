"""painterbot: physically simulated Ender 3 painting gym + training pipeline."""
from .config import SimConfig, gouache_medium
from .machine import PaintingMachine
from .strokes import Reload, Stroke, StrokeCompiler, strokes_from_json

__all__ = ["SimConfig", "gouache_medium", "PaintingMachine", "Stroke", "Reload", "StrokeCompiler",
           "strokes_from_json"]
