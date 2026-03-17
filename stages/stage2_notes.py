"""Stage 2: Single note composition.

This stage combines detected symbols into complete notes:
- Note number (1-7) + high dots = high octave notes
- Note number (1-7) + low dots = low octave notes
- Note number + duration lines = note duration (quarter, eighth, sixteenth, etc.)

Output: List of complete note dicts
Debug overlay: stage2_notes.png with note annotations
"""

import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional
from dataclasses import dataclass

# Debug colors
COLOR_NOTE = (0, 0, 255)         # Red
COLOR_OCTAVE = (255, 0, 0)       # Blue


@dataclass
class Note:
    """Represents a complete jianpu note."""
    value: str                    # "1"-"7" or "0" for rest
    pitch: str                    # MusicXML pitch (e.g., "C4", "D5")
    duration: int                 # Duration type (1=whole, 2=half, 4=quarter, 8=eighth, 16=sixteenth, 32=thirty-second)
    octave: int                   # Octave shift: 0=normal, 1=high (one octave up), -1=low
    x: float                      # X position (center of note number)
    y: float                      # Y position (center of note number)
    bbox: List                   # Bounding box of original number
    high_dots: int = 0           # Number of high dots (0-3)
    low_dots: int = 0            # Number of low dots (0-2)
    has_dot: bool = False        # Whether has a dot (dotted note)
    duration_lines: int = 0       # Number of duration lines (0-3)


@dataclass
class NoteCompositionResult:
    """Result of note composition."""
    notes: List[Note]             # Composed notes
    rest_count: int              # Number of rests


class NoteComposer:
    """Composes complete notes from detected symbols."""

    # Duration mapping: number of duration lines -> MusicXML duration
    DURATION_MAP = {
        0: 4,    # No line = quarter note
        1: 8,    # One line = eighth note
        2: 16,   # Two lines = sixteenth note
        3: 32,   # Three lines = thirty-second note
    }

    # Octave mapping: dot position + count -> octave shift
    # High dots above number: 1 dot = +1 octave, 2 dots = +2 octaves
    # Low dots below number: 1 dot = -1 octave, 2 dots = -2 octaves

    def __init__(self):
        """Initialize note composer."""
        pass

    def _get_bbox_center(self, bbox: List) -> tuple:
        """Get center coordinates from bounding box.

        Args:
            bbox: Bounding box (4 points).

        Returns:
            Tuple of (x, y) center coordinates.
        """
        xs = [p[0] for p in bbox]
        ys = [p[1] for p in bbox]
        return (sum(xs) / 4, sum(ys) / 4)

    def _calculate_octave(self, num_x: float, num_y: float,
                          high_dots: List[Dict],
                          low_dots: List[Dict]) -> int:
        """Calculate octave shift based on dot positions.

        Args:
            num_x: Note number center X.
            num_y: Note number center Y.
            high_dots: List of high dot dicts.
            low_dots: List of low dot dicts.

        Returns:
            Octave shift (-2 to +2).
        """
        # High dots: dots above the number
        octave_shift = 0

        # Check high dots
        for dot in high_dots:
            if dot["y"] < num_y:  # Above the number
                octave_shift += 1

        # Check low dots
        for dot in low_dots:
            if dot["y"] > num_y:  # Below the number
                octave_shift -= 1

        return octave_shift

    def _get_duration(self, duration_lines: int) -> int:
        """Get MusicXML duration from number of duration lines.

        Args:
            duration_lines: Number of duration lines.

        Returns:
            MusicXML duration type.
        """
        return self.DURATION_MAP.get(duration_lines, 4)

    def compose_note(self, num: Dict, high_dots: List[Dict],
                    low_dots: List[Dict], duration_lines: List[Dict]) -> Note:
        """Compose a single note from symbols.

        Args:
            num: Number dict from OCR.
            high_dots: List of high dot dicts near this number.
            low_dots: List of low dot dicts near this number.
            duration_lines: List of duration line dicts near this number.

        Returns:
            Composed Note object.
        """
        value = num.get("value", "1")
        bbox = num.get("bbox", [])
        # Handle numpy array bbox
        if bbox is None or (hasattr(bbox, '__len__') and len(bbox) == 0):
            x, y = 0.0, 0.0
        else:
            x, y = self._get_bbox_center(bbox)

        # Calculate octave shift
        octave = self._calculate_octave(x, y, high_dots, low_dots)

        # Count high/low dots
        high_count = len([d for d in high_dots if d["y"] < y])
        low_count = len([d for d in low_dots if d["y"] > y])

        # Count duration lines
        dur_lines_count = len(duration_lines)

        # Determine pitch based on value and octave
        # Base pitch without octave (middle C octave)
        base_pitches = {
            "1": "C", "2": "D", "3": "E", "4": "F",
            "5": "G", "6": "A", "7": "B", "0": None
        }

        base = base_pitches.get(value)
        if base:
            # Apply octave shift: base octave is 4
            actual_octave = 4 + octave
            pitch = f"{base}{actual_octave}"
        else:
            pitch = None  # Rest

        # Get duration
        duration = self._get_duration(dur_lines_count)

        return Note(
            value=value,
            pitch=pitch,
            duration=duration,
            octave=octave,
            x=x,
            y=y,
            bbox=bbox,
            high_dots=high_count,
            low_dots=low_count,
            duration_lines=dur_lines_count
        )

    def process(self, symbol_result) -> NoteCompositionResult:
        """Compose complete notes from symbol detection result.

        Args:
            symbol_result: SymbolDetectionResult from stage 1.

        Returns:
            NoteCompositionResult with composed notes.
        """
        numbers = symbol_result.numbers
        high_dots = symbol_result.high_dots
        low_dots = symbol_result.low_dots
        duration_lines = symbol_result.duration_lines

        # Group symbols by proximity to each number
        notes = []
        rest_count = 0

        for num in numbers:
            bbox = num.get("bbox", [])
            # Handle numpy array or empty bbox
            if bbox is None or (hasattr(bbox, '__len__') and len(bbox) == 0):
                continue

            num_x, num_y = self._get_bbox_center(bbox)

            # Find high dots near this number
            nearby_high = []
            for dot in high_dots:
                if abs(dot["x"] - num_x) < 25 and abs(dot["y"] - num_y) < 35:
                    nearby_high.append(dot)

            # Find low dots near this number
            nearby_low = []
            for dot in low_dots:
                if abs(dot["x"] - num_x) < 25 and abs(dot["y"] - num_y) < 35:
                    nearby_low.append(dot)

            # Find duration lines near this number
            nearby_duration = []
            for line in duration_lines:
                # Duration lines are below the number
                if (abs(line.get("x1", 0) - num_x) < 20 and
                    line.get("y1", 0) > num_y):
                    nearby_duration.append(line)

            # Compose note
            note = self.compose_note(num, nearby_high, nearby_low, nearby_duration)
            notes.append(note)

            if note.value == "0":
                rest_count += 1

        return NoteCompositionResult(
            notes=notes,
            rest_count=rest_count
        )

    def create_debug_overlay(self, img: np.ndarray, result: NoteCompositionResult) -> np.ndarray:
        """Create debug overlay showing composed notes.

        Args:
            img: Input image (BGR).
            result: Note composition result.

        Returns:
            Debug overlay image.
        """
        if len(img.shape) == 2:
            overlay = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        else:
            overlay = img.copy()

        # Draw each note
        for note in result.notes:
            x, y = int(note.x), int(note.y)

            # Draw note value
            label = f"{note.value}"
            if note.high_dots > 0:
                label += f"+{note.high_dots}h"
            if note.low_dots > 0:
                label += f"+{note.low_dots}l"
            if note.duration_lines > 0:
                label += f"+{note.duration_lines}d"

            cv2.putText(overlay, label, (x - 20, y + 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_NOTE, 2)

            # Draw pitch and duration below
            pitch_text = f"{note.pitch or 'REST'}/{note.duration}"
            cv2.putText(overlay, pitch_text, (x - 20, y + 25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLOR_OCTAVE, 1)

        return overlay

    def save_debug_overlay(self, img: np.ndarray, result: NoteCompositionResult,
                          output_path: Path) -> None:
        """Save debug overlay image.

        Args:
            img: Input image.
            result: Note composition result.
            output_path: Output file path.
        """
        overlay = self.create_debug_overlay(img, result)
        cv2.imwrite(str(output_path), overlay)


def compose_note(symbol_result,
                output_path: Optional[Path] = None) -> NoteCompositionResult:
    """Convenience function to compose notes from symbols.

    Args:
        symbol_result: SymbolDetectionResult from stage 1.
        output_path: Optional path to save debug overlay (not used, handled by pipeline).

    Returns:
        NoteCompositionResult with composed notes.
    """
    composer = NoteComposer()
    result = composer.process(symbol_result)

    return result
