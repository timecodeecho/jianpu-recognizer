"""MusicXML generation module.

Generates MusicXML files from parsed symbol data.
"""

import math
from typing import Dict, List, Optional
from pathlib import Path

from music21 import stream, note, tempo, meter, instrument, metadata

import config


class MusicXMLGenerator:
    """Generates MusicXML files from parsed symbol data."""

    def __init__(self):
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
        # Handle invalid or zero duration
        if duration is None or duration <= 0:
            return (1, 0)  # Default to quarter note

        # Map duration to MusicXML values
        # 1.0 = quarter = 1
        # 0.5 = eighth = 2
        # 0.25 = sixteenth = 4
        # 0.75 = dotted quarter = 1 with 1 dot

        if duration >= 1.0:
            # Quarter note or longer
            if abs(duration - 1.0) < 0.01:
                return (1, 0)
            elif abs(duration - 1.5) < 0.01:
                return (1, 1)
            elif abs(duration - 2.0) < 0.01:
                return (2, 0)
            elif abs(duration - 3.0) < 0.01:
                return (2, 1)
            elif duration >= 4.0:
                return (4, 0)  # Whole note
            else:
                return (1, 0)  # Default to quarter
        else:
            # Shorter than quarter
            if abs(duration - 0.5) < 0.01:
                return (2, 0)
            elif abs(duration - 0.25) < 0.01:
                return (4, 0)
            elif abs(duration - 0.125) < 0.01:
                return (8, 0)
            elif abs(duration - 0.75) < 0.01:
                return (1, 1)
            elif duration >= 0.0625:  # 1/16 or longer
                denom = int(round(1.0 / duration))
                return (denom, 0)
            else:
                return (8, 0)  # Default to 16th

    def create_note(self, note_data: Dict) -> Optional[note.Note]:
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
                      time_signature: Optional[Dict]) -> stream.Measure:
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
                # Insert note at the end of the measure
                m.insert(n)

        return m

    def generate(self, parsed_data: Dict, output_path: str = None) -> stream.Stream:
        """Generate MusicXML from parsed symbol data.

        Args:
            parsed_data: Parsed symbol data from parser.
            output_path: Optional path to save MusicXML.

        Returns:
            music21 Stream object.
        """
        try:
            # Create score
            score = stream.Score()

            # Add metadata
            title = parsed_data.get("title", "Untitled")
            md = metadata.Metadata()
            md.title = title
            score.metadata = md

            # Create part
            part = stream.Part()
            part.id = "P1"

            # Add instrument
            flute = instrument.Flute()
            part.insert(0, flute)

            # Add tempo
            t = tempo.MetronomeMark(number=config.DEFAULT_TEMPO)
            part.insert(0, t)

            # Add time signature
            time_sig = parsed_data.get("time_signature")
            if time_sig:
                ts = meter.TimeSignature(f"{time_sig['beat_count']}/{time_sig['beat_type']}")
            else:
                # Use default with warning
                ts = meter.TimeSignature(f"{config.DEFAULT_BEAT_COUNT}/{config.DEFAULT_BEAT_TYPE}")
                print(f"Warning: No time signature detected, using default 4/4")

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

            # Add part to score - check for duplicates first
            existing_offsets = []
            for elem in score:
                existing_offsets.append(elem.offset)

            if 0 not in existing_offsets:
                score.insert(0, part)
            else:
                # Remove existing element at offset 0 if any
                score.remove(part, recurse=False)

            # Save if path provided
            if output_path:
                score.write("musicxml", fp=output_path)

            return score

        except Exception as e:
            # Print detailed error info for debugging
            print(f"\n!!! MusicXML Generation Error !!!")
            print(f"Error: {str(e)}")

            # Print notes data for debugging
            notes = parsed_data.get("notes", [])
            print(f"\nNotes count: {len(notes)}")
            if notes:
                print("First 5 notes:")
                for i, n in enumerate(notes[:5]):
                    print(f"  {i}: {n}")

            print(f"\nBar indices: {set(n.get('bar_index', 0) for n in notes)}")

            # Re-raise to let caller handle
            raise


def generate_musicxml(parsed_data: Dict, output_path: str) -> stream.Stream:
    """Convenience function to generate MusicXML.

    Args:
        parsed_data: Parsed symbol data.
        output_path: Path to save MusicXML file.

    Returns:
        music21 Stream object.
    """
    generator = MusicXMLGenerator()
    return generator.generate(parsed_data, output_path)


def generate_musicxml_string(parsed_data: Dict) -> str:
    """Generate MusicXML as string.

    Args:
        parsed_data: Parsed symbol data.

    Returns:
        MusicXML string.
    """
    generator = MusicXMLGenerator()
    score = generator.generate(parsed_data)
    return score.write("musicxml")
