"""Stage 5: MusicXML output.

This stage converts the final jianpu data to MusicXML format:
- Merge all rows into a single part
- Use default time signature (4/4) and key (C major)
- Output standard MusicXML file

Output: MusicXML file
"""

import numpy as np
from pathlib import Path
from typing import List, Dict, Optional
from dataclasses import dataclass

from .stage4_row import RowCompositionResult

# Import music21 directly
from music21 import stream, note, tempo, meter, instrument, metadata

# Import config for defaults
import config


@dataclass
class MusicXMLResult:
    """Result of MusicXML generation."""
    success: bool
    output_path: Optional[Path] = None
    error: Optional[str] = None


class MusicXMLGenerator:
    """Generates MusicXML files from jianpu data."""

    def __init__(self, beat_count: int = 4, beat_type: int = 4, tempo: int = 90):
        """Initialize MusicXML generator.

        Args:
            beat_count: Number of beats per bar (default 4).
            beat_type: Note type for one beat (default 4 = quarter).
            tempo: Tempo in BPM (default 90).
        """
        self.beat_count = beat_count
        self.beat_type = beat_type
        self.tempo = tempo
        self.divisions = config.MUSICXML_DIVISIONS

    def jianpu_to_midi_pitch(self, note_value: str, octave_shift: int = 0) -> int:
        """Convert jianpu note to MIDI pitch number.

        Args:
            note_value: Jianpu note value ("1"-"7", "0" for rest).
            octave_shift: Octave shift from dots (+ for higher, - for lower).

        Returns:
            MIDI pitch number (60 = middle C).
        """
        if note_value == "0":
            return -1  # Rest

        # Base mapping: jianpu 1-7 to C4-B4 (middle C octave)
        base_mapping = {
            "1": 60,  # C4
            "2": 62,  # D4
            "3": 64,  # E4
            "4": 65,  # F4
            "5": 67,  # G4
            "6": 69,  # A4
            "7": 71   # B4
        }

        base_pitch = base_mapping.get(note_value, 60)
        # Each octave shift is 12 semitones
        midi_pitch = base_pitch + (octave_shift * 12)

        return midi_pitch

    def duration_to_musicxml(self, duration: float) -> tuple:
        """Convert duration to MusicXML format.

        Args:
            duration: Duration in beats (1.0 = quarter note).

        Returns:
            Tuple of (duration_value, dots).
        """
        if duration is None or duration <= 0:
            return (1, 0)

        if duration >= 1.0:
            if abs(duration - 1.0) < 0.01:
                return (1, 0)
            elif abs(duration - 1.5) < 0.01:
                return (1, 1)
            elif abs(duration - 2.0) < 0.01:
                return (2, 0)
            elif abs(duration - 3.0) < 0.01:
                return (2, 1)
            elif duration >= 4.0:
                return (4, 0)
            else:
                return (1, 0)
        else:
            if abs(duration - 0.5) < 0.01:
                return (2, 0)
            elif abs(duration - 0.25) < 0.01:
                return (4, 0)
            elif abs(duration - 0.125) < 0.01:
                return (8, 0)
            elif abs(duration - 0.75) < 0.01:
                return (1, 1)
            elif duration >= 0.0625:
                denom = int(round(1.0 / duration))
                return (denom, 0)
            else:
                return (8, 0)

    def create_note(self, note_data: Dict):
        """Create a music21 Note object.

        Args:
            note_data: Note data dictionary.

        Returns:
            music21 Note object or None for rests.
        """
        note_value = str(note_data.get("value", "1"))

        # Handle rest
        if note_value == "0" or note_data.get("type") == "rest":
            rest = note.Rest()
            duration_value, dots = self.duration_to_musicxml(note_data.get("duration", 1.0))
            rest.duration = note.Duration(duration_value)
            rest.duration.dots = dots
            return rest

        # Get pitch
        octave_shift = note_data.get("octave_shift", 0)
        midi_pitch = self.jianpu_to_midi_pitch(note_value, octave_shift)

        if midi_pitch < 0:
            return None

        # Create note
        n = note.Note()
        n.pitch.midi = midi_pitch

        # Set duration
        duration_value, dots = self.duration_to_musicxml(note_data.get("duration", 1.0))
        n.duration = note.Duration(duration_value)
        n.duration.dots = dots

        return n

    def create_measure(self, notes: List[Dict], measure_number: int,
                      time_signature: Optional[Dict]):
        """Create a music21 Measure.

        Args:
            notes: List of notes in this measure.
            measure_number: Measure number.
            time_signature: Time signature dict.

        Returns:
            music21 Measure object.
        """
        m = stream.Measure(number=measure_number)

        # Add time signature if provided
        if time_signature:
            ts = meter.TimeSignature(f"{time_signature['beat_count']}/{time_signature['beat_type']}")
            m.timeSignature = ts

        # Add notes
        for note_data in notes:
            n = self.create_note(note_data)
            if n:
                m.insert(n)

        return m

    def _convert_note_to_dict(self, note_obj) -> Dict:
        """Convert Note object to dict for internal use.

        Args:
            note_obj: Note from stage 2.

        Returns:
            Dict format for musicxml generation.
        """
        return {
            "value": note_obj.value,
            "duration": note_obj.duration / 4.0,
            "octave_shift": note_obj.octave,
            "type": "rest" if note_obj.value == "0" else "note"
        }

    def _convert_bar_to_notes(self, bar) -> List[Dict]:
        """Convert Bar to list of note dicts.

        Args:
            bar: Bar from stage 3.

        Returns:
            List of note dicts with bar_index.
        """
        notes = []
        for note_obj in bar.notes:
            note_dict = self._convert_note_to_dict(note_obj)
            note_dict["bar_index"] = bar.index
            notes.append(note_dict)
        return notes

    def process(self, row_result: RowCompositionResult,
                output_path: Optional[Path] = None) -> MusicXMLResult:
        """Generate MusicXML from row composition result.

        Args:
            row_result: RowCompositionResult from stage 4.
            output_path: Path to save MusicXML file.

        Returns:
            MusicXMLResult with generation status.
        """
        if not row_result.rows:
            return MusicXMLResult(
                success=False,
                error="No rows found in data"
            )

        # Flatten all notes from all rows
        all_notes = []
        for row in row_result.rows:
            for bar in row.bars:
                all_notes.extend(self._convert_bar_to_notes(bar))

        if not all_notes:
            return MusicXMLResult(
                success=False,
                error="No notes found"
            )

        # Build parsed data structure
        parsed_data = {
            "title": "Untitled",
            "time_signature": {
                "beat_count": self.beat_count,
                "beat_type": self.beat_type
            },
            "notes": all_notes
        }

        try:
            # Create score
            score = stream.Score()

            # Add metadata
            md = metadata.Metadata()
            md.title = parsed_data.get("title", "Untitled")
            score.metadata = md

            # Create part
            part = stream.Part()
            part.id = "P1"

            # Add instrument
            flute = instrument.Flute()
            part.insert(0, flute)

            # Add tempo
            t = tempo.MetronomeMark(number=self.tempo)
            part.insert(0, t)

            # Add time signature
            time_sig = parsed_data.get("time_signature")
            if time_sig:
                ts = meter.TimeSignature(f"{time_sig['beat_count']}/{time_sig['beat_type']}")
            else:
                ts = meter.TimeSignature(f"{self.beat_count}/{self.beat_type}")

            part.insert(0, ts)

            # Get notes
            notes = parsed_data.get("notes", [])

            # Group notes by bar
            bars = {}
            for note_data in notes:
                bar_index = note_data.get("bar_index", 0)
                if bar_index not in bars:
                    bars[bar_index] = []
                bars[bar_index].append(note_data)

            # Create measures
            for bar_index in sorted(bars.keys()):
                bar_notes = bars[bar_index]
                m = self.create_measure(bar_notes, bar_index + 1, time_sig)
                part.append(m)

            # Add part to score
            existing_offsets = []
            for elem in score:
                existing_offsets.append(elem.offset)

            if 0 not in existing_offsets:
                score.insert(0, part)
            else:
                score.remove(part, recurse=False)

            # Save if path provided
            if output_path:
                score.write("musicxml", fp=str(output_path))
                return MusicXMLResult(
                    success=True,
                    output_path=output_path
                )
            else:
                score.write("musicxml")
                return MusicXMLResult(success=True)

        except Exception as e:
            return MusicXMLResult(
                success=False,
                error=str(e)
            )

    def generate_string(self, row_result: RowCompositionResult) -> str:
        """Generate MusicXML as string.

        Args:
            row_result: RowCompositionResult from stage 4.

        Returns:
            MusicXML string.
        """
        # Flatten all notes
        all_notes = []
        for row in row_result.rows:
            for bar in row.bars:
                all_notes.extend(self._convert_bar_to_notes(bar))

        parsed_data = {
            "title": "Untitled",
            "time_signature": {
                "beat_count": self.beat_count,
                "beat_type": self.beat_type
            },
            "notes": all_notes
        }

        # Create score
        score = stream.Score()
        md = metadata.Metadata()
        md.title = parsed_data.get("title", "Untitled")
        score.metadata = md

        part = stream.Part()
        part.id = "P1"

        flute = instrument.Flute()
        part.insert(0, flute)

        t = tempo.MetronomeMark(number=self.tempo)
        part.insert(0, t)

        ts = meter.TimeSignature(f"{self.beat_count}/{self.beat_type}")
        part.insert(0, ts)

        notes = parsed_data.get("notes", [])
        bars = {}
        for note_data in notes:
            bar_index = note_data.get("bar_index", 0)
            if bar_index not in bars:
                bars[bar_index] = []
            bars[bar_index].append(note_data)

        for bar_index in sorted(bars.keys()):
            bar_notes = bars[bar_index]
            m = self.create_measure(bar_notes, bar_index + 1, None)
            part.append(m)

        score.insert(0, part)
        return score.write("musicxml")


def generate_musicxml(row_result: RowCompositionResult,
                     output_path: Optional[Path] = None,
                     beat_count: int = 4,
                     beat_type: int = 4,
                     tempo: int = 90) -> MusicXMLResult:
    """Convenience function to generate MusicXML.

    Args:
        row_result: RowCompositionResult from stage 4.
        output_path: Path to save MusicXML file.
        beat_count: Number of beats per bar.
        beat_type: Note type for one beat.
        tempo: Tempo in BPM.

    Returns:
        MusicXMLResult with generation status.
    """
    generator = MusicXMLGenerator(
        beat_count=beat_count,
        beat_type=beat_type,
        tempo=tempo
    )
    return generator.process(row_result, output_path)
