"""Stage 4: Row composition.

This stage groups bars into rows (systems):
- Detect horizontal gaps to identify separate rows
- Handle continuation from previous rows (bar lines at edges)

Output: List of rows, each containing bars
Debug overlay: stage4_row.png showing row divisions
"""

import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional
from dataclasses import dataclass

from .stage3_bars import Bar, BarCompositionResult

# Debug colors
COLOR_ROW = (255, 165, 0)  # Orange


@dataclass
class Row:
    """Represents a row (system) in jianpu."""
    index: int                      # Row number (0-based)
    bars: List[Bar]                # Bars in this row
    start_y: float                 # Start Y position
    end_y: float                   # End Y position
    start_x: float                 # Start X position
    end_x: float                   # End X position


@dataclass
class RowCompositionResult:
    """Result of row composition."""
    rows: List[Row]                 # All rows
    row_count: int                 # Total number of rows


class RowComposer:
    """Composes rows from bars."""

    def __init__(self, row_gap_threshold: float = 100):
        """Initialize row composer.

        Args:
            row_gap_threshold: Minimum vertical gap to detect separate rows.
        """
        self.row_gap_threshold = row_gap_threshold

    def _detect_row_divisions(self, bars: List[Bar], image_height: int) -> List[int]:
        """Detect row divisions based on bar Y positions.

        Args:
            bars: List of bars.
            image_height: Height of the image.

        Returns:
            List of Y positions where rows should be divided.
        """
        if not bars:
            return []

        # Get all unique Y positions
        bar_ys = []
        for bar in bars:
            for note in bar.notes:
                bar_ys.append(note.y)
                break  # Just get first note in bar

        if not bar_ys:
            return []

        # Sort Y positions
        bar_ys = sorted(set(bar_ys))

        # Find gaps
        gaps = []
        for i in range(len(bar_ys) - 1):
            gap = bar_ys[i + 1] - bar_ys[i]
            if gap > self.row_gap_threshold:
                # This is a gap between rows
                mid_y = (bar_ys[i] + bar_ys[i + 1]) / 2
                gaps.append(mid_y)

        return gaps

    def process(self, bar_result: BarCompositionResult,
                image_height: int) -> RowCompositionResult:
        """Compose rows from bars.

        Args:
            bar_result: BarCompositionResult from stage 3.
            image_height: Height of the image for gap detection.

        Returns:
            RowCompositionResult with grouped rows.
        """
        bars = bar_result.bars

        if not bars:
            return RowCompositionResult(rows=[], row_count=0)

        # Detect row divisions
        row_gaps = self._detect_row_divisions(bars, image_height)

        # Group bars into rows
        rows = []
        current_row_bars = []
        current_row_start_y = None
        current_row_end_y = None

        for bar in bars:
            # Get first note Y position
            if not bar.notes:
                continue
            note_y = bar.notes[0].y

            # Check if this bar should start a new row
            if current_row_start_y is None:
                # First bar
                current_row_start_y = note_y
                current_row_end_y = note_y
                current_row_bars = [bar]
            else:
                # Check if there's a gap
                is_new_row = False
                for gap in row_gaps:
                    if current_row_end_y < gap <= note_y:
                        is_new_row = True
                        break

                if is_new_row:
                    # Save current row
                    if current_row_bars:
                        start_x = min(b.start_x for b in current_row_bars)
                        end_x = max(b.end_x for b in current_row_bars)
                        row = Row(
                            index=len(rows),
                            bars=current_row_bars,
                            start_y=current_row_start_y,
                            end_y=current_row_end_y,
                            start_x=start_x,
                            end_x=end_x
                        )
                        rows.append(row)

                    # Start new row
                    current_row_bars = [bar]
                    current_row_start_y = note_y
                    current_row_end_y = note_y
                else:
                    # Add to current row
                    current_row_bars.append(bar)
                    current_row_end_y = note_y

        # Don't forget the last row
        if current_row_bars:
            start_x = min(b.start_x for b in current_row_bars)
            end_x = max(b.end_x for b in current_row_bars)
            row = Row(
                index=len(rows),
                bars=current_row_bars,
                start_y=current_row_start_y,
                end_y=current_row_end_y,
                start_x=start_x,
                end_x=end_x
            )
            rows.append(row)

        # Handle case where there's only one row
        if len(rows) == 0 and bars:
            start_x = min(b.start_x for b in bars)
            end_x = max(b.end_x for b in bars)
            start_y = min(b.start_x for b in bars)
            end_y = max(b.end_x for b in bars)
            row = Row(
                index=0,
                bars=bars,
                start_y=start_y,
                end_y=end_y,
                start_x=start_x,
                end_x=end_x
            )
            rows.append(row)

        return RowCompositionResult(
            rows=rows,
            row_count=len(rows)
        )

    def create_debug_overlay(self, img: np.ndarray,
                            result: RowCompositionResult) -> np.ndarray:
        """Create debug overlay showing row divisions.

        Args:
            img: Input image (BGR).
            result: Row composition result.

        Returns:
            Debug overlay image.
        """
        if len(img.shape) == 2:
            overlay = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        else:
            overlay = img.copy()

        # Draw row boundaries
        for row in result.rows:
            # Draw horizontal line at row start
            y = int(row.start_y)
            cv2.line(overlay, (0, y), (overlay.shape[1], y),
                    COLOR_ROW, 1)

            # Draw row number
            cv2.putText(overlay, f"Row {row.index + 1}",
                       (10, y + 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                       COLOR_ROW, 2)

        return overlay

    def save_debug_overlay(self, img: np.ndarray, result: RowCompositionResult,
                          output_path: Path) -> None:
        """Save debug overlay image.

        Args:
            img: Input image.
            result: Row composition result.
            output_path: Output file path.
        """
        overlay = self.create_debug_overlay(img, result)
        cv2.imwrite(str(output_path), overlay)


def compose_row(bar_result: BarCompositionResult,
                image_height: int,
                output_path: Optional[Path] = None) -> RowCompositionResult:
    """Convenience function to compose rows from bars.

    Args:
        bar_result: BarCompositionResult from stage 3.
        image_height: Height of the image.
        output_path: Optional path to save debug overlay.

    Returns:
        RowCompositionResult with grouped rows.
    """
    composer = RowComposer()
    result = composer.process(bar_result, image_height)

    return result
