"""Symbol parser module.

Handles context logic for determining note duration, rhythm patterns,
and distinguishing slurs from duration lines.
"""

import math
from typing import List, Dict, Optional, Tuple

import config


class SymbolParser:
    """Parses recognized symbols and determines note properties."""

    def __init__(self):
        pass

    def calculate_distance(self, pos1: Tuple[float, float],
                          pos2: Tuple[float, float]) -> float:
        """Calculate Euclidean distance between two positions.

        Args:
            pos1: First position (x, y).
            pos2: Second position (x, y).

        Returns:
            Distance.
        """
        return math.sqrt((pos1[0] - pos2[0])**2 + (pos1[1] - pos2[1])**2)

    def is_above(self, dot_pos: Tuple[float, float],
                 note_pos: Tuple[float, float]) -> bool:
        """Check if a dot is above a note.

        Args:
            dot_pos: Dot position (x, y).
            note_pos: Note position (x, y).

        Returns:
            True if dot is above note.
        """
        # Dot is above if y is less (image coordinate system)
        return dot_pos[1] < note_pos[1]

    def is_below(self, dot_pos: Tuple[float, float],
                 note_pos: Tuple[float, float]) -> bool:
        """Check if a dot is below a note.

        Args:
            dot_pos: Dot position (x, y).
            note_pos: Note position (x, y).

        Returns:
            True if dot is below note.
        """
        # Dot is below if y is greater
        return dot_pos[1] > note_pos[1]

    def is_near(self, pos1: Tuple[float, float],
                pos2: Tuple[float, float], threshold: float = 30) -> bool:
        """Check if two positions are near each other.

        Args:
            pos1: First position.
            pos2: Second position.
            threshold: Distance threshold.

        Returns:
            True if positions are within threshold.
        """
        return self.calculate_distance(pos1, pos2) < threshold

    def associate_dots_to_notes(self, notes: List[Dict],
                                 high_dots: List[Dict],
                                 low_dots: List[Dict]) -> List[Dict]:
        """Associate dots with notes.

        Args:
            notes: List of note positions.
            high_dots: List of high note dots.
            low_dots: List of low note dots.

        Returns:
            Updated notes with dot counts.
        """
        # Make a copy of notes
        result_notes = []
        for note in notes:
            result_notes.append({
                **note,
                "high_dots": 0,
                "low_dots": 0,
                "octave_shift": 0
            })

        # Associate high dots
        for dot in high_dots:
            dot_pos = (dot["x"], dot["y"])
            for note in result_notes:
                note_pos = (note["x"], note["y"])
                if self.is_near(dot_pos, note_pos, threshold=40):
                    if self.is_above(dot_pos, note_pos):
                        note["high_dots"] += 1
                        break

        # Associate low dots
        for dot in low_dots:
            dot_pos = (dot["x"], dot["y"])
            for note in result_notes:
                note_pos = (note["x"], note["y"])
                if self.is_near(dot_pos, note_pos, threshold=40):
                    if self.is_below(dot_pos, note_pos):
                        note["low_dots"] += 1
                        break

        # Calculate octave shift based on dot count
        for note in result_notes:
            # One dot above = high octave (1 octave up)
            # Two dots above = 2 octaves up
            # One dot below = low octave (1 octave down)
            # Two dots below = 2 octaves down
            note["octave_shift"] = note["high_dots"] - note["low_dots"]

        return result_notes

    def distinguish_slur_from_duration_line(self, lines: List[Dict],
                                            notes: List[Dict]) -> Dict[str, List[Dict]]:
        """Distinguish slurs from duration lines based on context.

        Distinction rules:
        - Duration lines: below a note, short, horizontal
        - Slurs: between two notes or spanning multiple notes

        Args:
            lines: List of detected lines.
            notes: List of notes with positions.

        Returns:
            Dictionary with 'duration_lines' and 'slurs' lists.
        """
        duration_lines = []
        slurs = []

        for line in lines:
            line_y = (line["y1"] + line["y2"]) / 2

            # Check if line is near any note
            near_notes = []
            for note in notes:
                note_y = note["y"]
                if abs(line_y - note_y) < 30:
                    # Check if line is horizontally near the note
                    line_x1, line_x2 = line["x1"], line["x2"]
                    note_x = note["x"]
                    if min(line_x1, line_x2) < note_x < max(line_x1, line_x2):
                        near_notes.append(note)

            # If line connects two or more notes, it's a slur
            if len(near_notes) >= 2:
                slurs.append(line)
            # If line is directly below a single note, it's a duration line
            elif len(near_notes) == 1:
                # Also check line position - duration lines are below notes
                note_y = near_notes[0]["y"]
                if line_y > note_y:
                    duration_lines.append(line)
                else:
                    slurs.append(line)
            else:
                # If we can't determine, use length as heuristic
                # Short lines are likely duration lines
                if line["length"] < config.SLUR_MIN_LENGTH:
                    duration_lines.append(line)
                else:
                    slurs.append(line)

        return {
            "duration_lines": duration_lines,
            "slurs": slurs
        }

    def assign_duration_to_notes(self, notes: List[Dict],
                                  duration_lines: List[Dict]) -> List[Dict]:
        """Assign duration values to notes based on duration lines.

        Duration rules:
        - No line = quarter note (1 beat)
        - One line = eighth note (1/2 beat)
        - Two lines = sixteenth note (1/4 beat)

        Args:
            notes: List of notes.
            duration_lines: List of duration lines.

        Returns:
            Updated notes with duration.
        """
        result_notes = []

        for note in notes:
            note_pos = (note["x"], note["y"])
            duration_count = 0

            # Count duration lines below this note
            for line in duration_lines:
                line_y = (line["y1"] + line["y2"]) / 2
                line_x1, line_x2 = min(line["x1"], line["x2"]), max(line["x1"], line["x2"])

                # Check if line is below the note and horizontally aligned
                if line_y > note["y"] - 10 and line_y < note["y"] + 50:
                    if line_x1 < note_pos[0] < line_x2:
                        duration_count += 1

            # Calculate duration
            # Base duration is quarter note (1.0)
            # Each duration line halves the duration
            duration = 1.0 / (2 ** duration_count)

            result_notes.append({
                **note,
                "duration": duration,
                "duration_lines_count": duration_count
            })

        return result_notes

    def calculate_beat_position(self, notes: List[Dict],
                                 bar_lines: List[Dict],
                                 beat_count: int = 4) -> List[Dict]:
        """Calculate beat position for each note within a bar.

        Args:
            notes: List of notes with durations.
            bar_lines: List of bar line positions.
            beat_count: Beats per bar (time signature).

        Returns:
            Notes with beat position information.
        """
        if not notes:
            return []

        # Sort notes by x position
        sorted_notes = sorted(notes, key=lambda n: n["x"])

        # Calculate bar boundaries
        bar_boundaries = []
        for bar_line in sorted(bar_lines, key=lambda b: (b["x1"] + b["x2"]) / 2):
            bar_x = (bar_line["x1"] + bar_line["x2"]) / 2
            bar_boundaries.append(bar_x)

        # Add start (0) and end (image width) as boundaries
        img_width = max(n["x"] for n in notes) + 100
        bar_boundaries = [0] + bar_boundaries + [img_width]

        result_notes = []
        current_beat = 0
        accumulated_beats = 0

        for i, note in enumerate(sorted_notes):
            # Find which bar this note belongs to
            note_x = note["x"]
            bar_index = 0
            for j in range(len(bar_boundaries) - 1):
                if bar_boundaries[j] <= note_x < bar_boundaries[j + 1]:
                    bar_index = j
                    break

            # Reset if new bar
            if i == 0 or bar_index != prev_bar_index:
                accumulated_beats = 0
                prev_bar_index = bar_index

            # Assign beat position within the bar
            beat_in_bar = accumulated_beats % beat_count

            result_notes.append({
                **note,
                "bar_index": bar_index,
                "beat_in_bar": beat_in_bar,
                "beat_position": accumulated_beats
            })

            accumulated_beats += note["duration"]

        return result_notes

    def detect_rhythm_patterns(self, notes: List[Dict]) -> List[Dict]:
        """Detect common rhythm patterns.

        Args:
            notes: List of notes with beat positions.

        Returns:
            Notes with rhythm pattern information.
        """
        if len(notes) < 2:
            return notes

        result_notes = []

        for i, note in enumerate(notes):
            pattern = "unknown"

            if i > 0:
                prev_note = notes[i - 1]
                duration_prev = prev_note["duration"]
                duration_curr = note["duration"]

                # Check for common patterns
                if duration_prev == 0.5 and duration_curr == 0.5:
                    # Two eighth notes - could be running rhythm
                    pattern = "running"
                elif duration_prev == 0.5 and duration_curr == 0.25:
                    # Eighth + sixteenth
                    pattern = "eighth_sixteenth"
                elif duration_prev == 0.25 and duration_curr == 0.5:
                    # Sixteenth + eighth
                    pattern = "sixteenth_eighth"
                elif duration_prev == 0.25 and duration_curr == 0.25:
                    # Two sixteenth notes
                    pattern = "sixteenth"
                elif duration_curr == 0.75:
                    # Dotted quarter
                    pattern = "dotted_quarter"
                elif duration_curr == 1.5:
                    # Dotted half
                    pattern = "dotted_half"

            result_notes.append({
                **note,
                "rhythm_pattern": pattern
            })

        return result_notes

    def process(self, ocr_results: Dict, geometry_results: Dict) -> Dict:
        """Full symbol parsing pipeline.

        Args:
            ocr_results: OCR recognition results.
            geometry_results: Geometry detection results.

        Returns:
            Parsed symbol data.
        """
        # Get notes from OCR
        notes = ocr_results.get("numbers", [])

        # Get geometry
        high_dots = geometry_results.get("high_note_dots", [])
        low_dots = geometry_results.get("low_note_dots", [])
        lines = geometry_results.get("duration_lines", []) + geometry_results.get("slurs", [])
        bar_lines = geometry_results.get("bar_lines", [])

        # Convert bbox to center position
        notes_with_pos = []
        for note in notes:
            bbox = note["bbox"]
            x = (bbox[0][0] + bbox[2][0]) / 2
            y = (bbox[0][1] + bbox[2][1]) / 2
            notes_with_pos.append({
                "x": x,
                "y": y,
                "value": note["value"],
                "type": note.get("type", "note"),
                "confidence": note.get("confidence", 0)
            })

        # Associate dots with notes
        notes_with_dots = self.associate_dots_to_notes(
            notes_with_pos, high_dots, low_dots
        )

        # Distinguish slurs from duration lines
        line_classification = self.distinguish_slur_from_duration_line(
            lines, notes_with_dots
        )

        # Assign duration based on duration lines
        notes_with_duration = self.assign_duration_to_notes(
            notes_with_dots, line_classification["duration_lines"]
        )

        # Get time signature
        time_sig = ocr_results.get("time_signature")
        beat_count = time_sig["beat_count"] if time_sig else config.DEFAULT_BEAT_COUNT

        # Calculate beat positions
        notes_with_beats = self.calculate_beat_position(
            notes_with_duration, bar_lines, beat_count
        )

        # Detect rhythm patterns
        final_notes = self.detect_rhythm_patterns(notes_with_beats)

        return {
            "notes": final_notes,
            "duration_lines": line_classification["duration_lines"],
            "slurs": line_classification["slurs"],
            "bar_lines": bar_lines,
            "time_signature": ocr_results.get("time_signature"),
            "key_signature": ocr_results.get("key_signature"),
            "title": ocr_results.get("title")
        }


def parse_symbols(ocr_results: Dict, geometry_results: Dict) -> Dict:
    """Convenience function to parse symbols.

    Args:
        ocr_results: OCR recognition results.
        geometry_results: Geometry detection results.

    Returns:
        Parsed symbol data.
    """
    parser = SymbolParser()
    return parser.process(ocr_results, geometry_results)
