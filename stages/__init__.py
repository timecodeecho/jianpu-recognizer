"""Stages module for JianpuRecognizer.

This module implements the 6-stage pipeline:
- Stage 0: Watermark removal (HSV color filtering)
- Stage 1: Basic symbol detection (numbers, dots, lines)
- Stage 2: Single note composition
- Stage 3: Bar composition
- Stage 4: Row composition
- Stage 5: MusicXML output
"""

from .stage0_watermark import remove_watermark, WatermarkRemover
from .stage1_symbols import detect_symbols, SymbolDetector
from .stage2_notes import compose_note, NoteComposer
from .stage3_bars import compose_bar, BarComposer
from .stage4_row import compose_row, RowComposer
from .stage5_musicxml import generate_musicxml, MusicXMLGenerator
from .pipeline import process_image, JianpuPipeline, PipelineResult

__all__ = [
    # Stage 0
    "remove_watermark",
    "WatermarkRemover",
    # Stage 1
    "detect_symbols",
    "SymbolDetector",
    # Stage 2
    "compose_note",
    "NoteComposer",
    # Stage 3
    "compose_bar",
    "BarComposer",
    # Stage 4
    "compose_row",
    "RowComposer",
    # Stage 5
    "generate_musicxml",
    "MusicXMLGenerator",
    # Pipeline
    "process_image",
    "JianpuPipeline",
    "PipelineResult",
]
