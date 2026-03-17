"""Pipeline module to orchestrate all stages.

This module provides a unified interface to run all 6 stages:
- Stage 0: Watermark removal
- Stage 1: Symbol detection
- Stage 2: Note composition
- Stage 3: Bar composition
- Stage 4: Row composition
- Stage 5: MusicXML output
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Optional, Dict, Any, List
from dataclasses import dataclass

from .stage0_watermark import WatermarkRemover, WatermarkRemovalResult
from .stage1_symbols import SymbolDetector, SymbolDetectionResult
from .stage2_notes import NoteComposer, NoteCompositionResult
from .stage3_bars import BarComposer, BarCompositionResult
from .stage4_row import RowComposer, RowCompositionResult
from .stage5_musicxml import MusicXMLGenerator, MusicXMLResult


@dataclass
class PipelineResult:
    """Result of the full pipeline."""
    success: bool
    stages_completed: List[str]
    watermark_result: Optional[WatermarkRemovalResult] = None
    symbol_result: Optional[SymbolDetectionResult] = None
    note_result: Optional[NoteCompositionResult] = None
    bar_result: Optional[BarCompositionResult] = None
    row_result: Optional[RowCompositionResult] = None
    musicxml_result: Optional[MusicXMLResult] = None
    musicxml_path: Optional[Path] = None
    debug_outputs: Dict[str, Path] = None
    error: Optional[str] = None

    def __post_init__(self):
        if self.debug_outputs is None:
            self.debug_outputs = {}


class JianpuPipeline:
    """Main pipeline to process jianpu images."""

    def __init__(self,
                 beat_count: int = 4,
                 beat_type: int = 4,
                 tempo: int = 90,
                 save_debug: bool = True):
        """Initialize pipeline.

        Args:
            beat_count: Number of beats per bar.
            beat_type: Note type for one beat.
            tempo: Tempo in BPM.
            save_debug: Whether to save debug overlay images.
        """
        self.beat_count = beat_count
        self.beat_type = beat_type
        self.tempo = tempo
        self.save_debug = save_debug

    def run(self, image_path: str,
            output_dir: Optional[Path] = None) -> PipelineResult:
        """Run full pipeline on an image.

        Args:
            image_path: Path to input image.
            output_dir: Directory for output files.

        Returns:
            PipelineResult with all stage results.
        """
        stages_completed = []
        debug_outputs = {}

        # Ensure output directory
        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            input_stem = Path(image_path).stem
        else:
            input_stem = "output"

        try:
            # Stage 0: Load and preprocess image
            img = cv2.imread(str(image_path))
            if img is None:
                return PipelineResult(
                    success=False,
                    stages_completed=[],
                    error=f"Cannot load image: {image_path}"
                )

            # Stage 0: Watermark removal
            wm_remover = WatermarkRemover()
            wm_result = wm_remover.process(img)
            stages_completed.append("stage0_watermark")
            clean_img = wm_result.clean_image

            # Save watermark debug
            if output_dir and self.save_debug:
                wm_path = output_dir / f"{input_stem}_stage0_no_watermark.png"
                wm_remover.save_result(clean_img, wm_path)
                debug_outputs["stage0"] = wm_path

            # Stage 1: Symbol detection
            symbol_detector = SymbolDetector()
            symbol_result = symbol_detector.process(clean_img)
            stages_completed.append("stage1_symbols")

            # Save symbol debug
            if output_dir and self.save_debug:
                # Convert clean_img to binary for geometry detection
                gray = cv2.cvtColor(clean_img, cv2.COLOR_BGR2GRAY)
                _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)
                symbol_path = output_dir / f"{input_stem}_stage1_symbols.png"
                symbol_detector.save_debug_overlay(clean_img, symbol_result, symbol_path)
                debug_outputs["stage1"] = symbol_path

            # Stage 2: Note composition
            note_composer = NoteComposer()
            note_result = note_composer.process(symbol_result)
            stages_completed.append("stage2_notes")

            # Save note debug
            if output_dir and self.save_debug:
                note_path = output_dir / f"{input_stem}_stage2_notes.png"
                note_composer.save_debug_overlay(clean_img, note_result, note_path)
                debug_outputs["stage2"] = note_path

            # Stage 3: Bar composition
            bar_composer = BarComposer(self.beat_count, self.beat_type)
            bar_result = bar_composer.process(note_result, symbol_result.bar_lines)
            stages_completed.append("stage3_bars")

            # Save bar debug
            if output_dir and self.save_debug:
                bar_path = output_dir / f"{input_stem}_stage3_bars.png"
                bar_composer.save_debug_overlay(clean_img, bar_result, bar_path)
                debug_outputs["stage3"] = bar_path

            # Stage 4: Row composition
            row_composer = RowComposer()
            row_result = row_composer.process(bar_result, clean_img.shape[0])
            stages_completed.append("stage4_row")

            # Save row debug
            if output_dir and self.save_debug:
                row_path = output_dir / f"{input_stem}_stage4_row.png"
                row_composer.save_debug_overlay(clean_img, row_result, row_path)
                debug_outputs["stage4"] = row_path

            # Stage 5: MusicXML output
            musicxml_generator = MusicXMLGenerator(
                beat_count=self.beat_count,
                beat_type=self.beat_type,
                tempo=self.tempo
            )
            musicxml_path = None
            if output_dir:
                musicxml_path = output_dir / f"{input_stem}.musicxml"

            musicxml_result = musicxml_generator.process(row_result, musicxml_path)
            stages_completed.append("stage5_musicxml")

            return PipelineResult(
                success=musicxml_result.success,
                stages_completed=stages_completed,
                watermark_result=wm_result,
                symbol_result=symbol_result,
                note_result=note_result,
                bar_result=bar_result,
                row_result=row_result,
                musicxml_result=musicxml_result,
                musicxml_path=musicxml_path,
                debug_outputs=debug_outputs
            )

        except Exception as e:
            return PipelineResult(
                success=False,
                stages_completed=stages_completed,
                error=str(e),
                debug_outputs=debug_outputs
            )


def process_image(image_path: str,
                  output_dir: Optional[Path] = None,
                  beat_count: int = 4,
                  beat_type: int = 4,
                  tempo: int = 90,
                  save_debug: bool = True) -> PipelineResult:
    """Convenience function to process a jianpu image.

    Args:
        image_path: Path to input image.
        output_dir: Directory for output files.
        beat_count: Number of beats per bar.
        beat_type: Note type for one beat.
        tempo: Tempo in BPM.
        save_debug: Whether to save debug overlay images.

    Returns:
        PipelineResult with all stage results.
    """
    pipeline = JianpuPipeline(
        beat_count=beat_count,
        beat_type=beat_type,
        tempo=tempo,
        save_debug=save_debug
    )
    return pipeline.run(image_path, output_dir)
