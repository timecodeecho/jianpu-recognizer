"""Stage 3: Bar composition.

This stage groups notes into bars (measures) using bar lines:
- Notes between two bar lines belong to the same bar
- Handle double bar lines (end of piece)

Output: List of bars, each containing notes
Debug overlay: stage3_bars.png showing bar divisions
"""

import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional
from dataclasses import dataclass

from .stage2_notes import Note, NoteCompositionResult

# Debug colors
COLOR_BAR_DIVIDER = (128, 0, 128)  # Purple


@dataclass
class Bar:
    """Represents a bar (measure) in jianpu."""
    index: int                     # Bar number (0-based)
    notes: List[Note]              # Notes in this bar
    start_x: float                 # Start X position
    end_x: float                   # End X position
    is_final: bool = False        # Whether this is the final bar (double line)


@dataclass
class BarCompositionResult:
    """Result of bar composition."""
    bars: List[Bar]                # All bars
    bar_count: int                # Total number of bars


class BarComposer:
    """Composes bars from notes and bar lines."""

    def __init__(self, beat_count: int = 4, beat_type: int = 4):
        """Initialize bar composer.

        Args:
            beat_count: Number of beats per bar (default 4).
            beat_type: Note type representing one beat (default 4 = quarter).
        """
        self.beat_count = beat_count
        self.beat_type = beat_type

    def _is_bar_line_at_position(self, bar_lines: List[Dict], x: float,
                                  tolerance: int = 30) -> bool:
        """Check if there's a bar line near the given X position.

        Args:
            bar_lines: List of bar line dicts.
            x: X position to check.
            tolerance: Tolerance in pixels.

        Returns:
            True if bar line is near the position.
        """
        for line in bar_lines:
            line_x = (line.get("x1", 0) + line.get("x2", 0)) / 2
            if abs(line_x - x) < tolerance:
                return True
        return False

    def _get_bar_line_x(self, bar_lines: List[Dict], x: float,
                        tolerance: int = 30) -> Optional[float]:
        """Get the X position of bar line near the given position.

        Args:
            bar_lines: List of bar line dicts.
            x: X position to search near.
            tolerance: Tolerance in pixels.

        Returns:
            Bar line X position or None.
        """
        for line in bar_lines:
            line_x = (line.get("x1", 0) + line.get("x2", 0)) / 2
            if abs(line_x - x) < tolerance:
                return line_x
        return None

    def process(self, note_result: NoteCompositionResult,
                bar_lines: List[Dict]) -> BarCompositionResult:
        """Compose bars from notes and bar lines.

        Args:
            note_result: NoteCompositionResult from stage 2.
            bar_lines: List of bar line dicts from stage 1.

        Returns:
            BarCompositionResult with grouped bars.
        """
        notes = note_result.notes

        if not notes:
            return BarCompositionResult(bars=[], bar_count=0)

        # Sort notes by X position
        sorted_notes = sorted(notes, key=lambda n: n.x)

        # Get all bar line X positions
        bar_line_xs = []
        for line in bar_lines:
            x = (line.get("x1", 0) + line.get("x2", 0)) / 2
            bar_line_xs.append(x)
        bar_line_xs.sort()

        # Group notes into bars
        bars = []
        current_bar_notes = []
        bar_start_x = sorted_notes[0].x if sorted_notes else 0

        for i, note in enumerate(sorted_notes):
            current_bar_notes.append(note)

            # Check if next note is after a bar line (or end of notes)
            next_note_x = sorted_notes[i + 1].x if i + 1 < len(sorted_notes) else float('inf')

            # Check if there's a bar line between current and next note
            has_bar_line = False
            is_final = False
            for bx in bar_line_xs:
                if bar_start_x < bx < next_note_x:
                    has_bar_line = True
                    # Check if double bar (very close pair)
                    other_bxs = [b for b in bar_line_xs if abs(b - bx) < 10]
                    is_final = len(other_bxs) >= 2
                    break

            # End of bar: either at bar line or end of notes
            if has_bar_line or i == len(sorted_notes) - 1:
                if current_bar_notes:
                    # Get end X position
                    if has_bar_line:
                        end_x = next_note_x
                    else:
                        end_x = current_bar_notes[-1].x

                    bar = Bar(
                        index=len(bars),
                        notes=current_bar_notes,
                        start_x=bar_start_x,
                        end_x=end_x,
                        is_final=is_final
                    )
                    bars.append(bar)

                    # Start new bar
                    current_bar_notes = []
                    if i < len(sorted_notes) - 1:
                        bar_start_x = next_note_x

        # Handle case where notes are at the beginning before any bar line
        if not bars and sorted_notes:
            # All notes in one bar
            bar = Bar(
                index=0,
                notes=sorted_notes,
                start_x=sorted_notes[0].x,
                end_x=sorted_notes[-1].x,
                is_final=False
            )
            bars.append(bar)

        return BarCompositionResult(
            bars=bars,
            bar_count=len(bars)
        )

    def create_debug_overlay(self, img: np.ndarray,
                            result: BarCompositionResult) -> np.ndarray:
        """Create debug overlay showing bar divisions.

        Args:
            img: Input image (BGR).
            result: Bar composition result.

        Returns:
            Debug overlay image.
        """
        if len(img.shape) == 2:
            overlay = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        else:
            overlay = img.copy()

        # Draw bar division lines
        for bar in result.bars:
            # Draw vertical line at bar start
            x = int(bar.start_x)
            cv2.line(overlay, (x, 0), (x, overlay.shape[0]),
                    COLOR_BAR_DIVIDER, 1)

            # Draw bar number
            if bar.notes:
                note_y = int(bar.notes[0].y)
                cv2.putText(overlay, f"Bar {bar.index + 1}",
                          (int(bar.start_x) + 10, note_y - 30),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                          (128, 0, 128), 1)

            # Mark final bar
            if bar.is_final:
                x = int(bar.end_x)
                cv2.line(overlay, (x, 0), (x, overlay.shape[0]),
                        (0, 255, 255), 2)

        return overlay

    def save_debug_overlay(self, img: np.ndarray, result: BarCompositionResult,
                          output_path: Path) -> None:
        """Save debug overlay image.

        Args:
            img: Input image.
            result: Bar composition result.
            output_path: Output file path.
        """
        overlay = self.create_debug_overlay(img, result)
        cv2.imwrite(str(output_path), overlay)


def compose_bar(note_result: NoteCompositionResult,
               bar_lines: List[Dict],
               output_path: Optional[Path] = None) -> BarCompositionResult:
    """Convenience function to compose bars from notes.

    Args:
        note_result: NoteCompositionResult from stage 2.
        bar_lines: List of bar line dicts from stage 1.
        output_path: Optional path to save debug overlay.

    Returns:
        BarCompositionResult with grouped bars.
    """
    composer = BarComposer()
    result = composer.process(note_result, bar_lines)

    return result
