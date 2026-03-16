"""Tests for musicxml module."""

import unittest
import sys
from pathlib import Path
import tempfile

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from modules.musicxml import MusicXMLGenerator, generate_musicxml


class TestMusicXMLGenerator(unittest.TestCase):
    """Test MusicXMLGenerator class."""

    def setUp(self):
        """Set up test fixtures."""
        self.generator = MusicXMLGenerator()

    def test_init(self):
        """Test generator initialization."""
        self.assertIsNotNone(self.generator)
        self.assertIsNotNone(self.generator.divisions)

    def test_jianpu_to_midi_pitch(self):
        """Test converting jianpu to MIDI pitch."""
        # Test basic mapping (C4 octave)
        self.assertEqual(self.generator.jianpu_to_midi_pitch("1"), 60)  # C4
        self.assertEqual(self.generator.jianpu_to_midi_pitch("2"), 62)  # D4
        self.assertEqual(self.generator.jianpu_to_midi_pitch("3"), 64)  # E4
        self.assertEqual(self.generator.jianpu_to_midi_pitch("4"), 65)  # F4
        self.assertEqual(self.generator.jianpu_to_midi_pitch("5"), 67)  # G4
        self.assertEqual(self.generator.jianpu_to_midi_pitch("6"), 69)  # A4
        self.assertEqual(self.generator.jianpu_to_midi_pitch("7"), 71)  # B4

    def test_jianpu_to_midi_pitch_rest(self):
        """Test rest (0) returns -1."""
        self.assertEqual(self.generator.jianpu_to_midi_pitch("0"), -1)

    def test_jianpu_to_midi_pitch_octave_shift(self):
        """Test octave shift."""
        # One octave up
        self.assertEqual(self.generator.jianpu_to_midi_pitch("1", octave_shift=1), 72)  # C5
        # One octave down
        self.assertEqual(self.generator.jianpu_to_midi_pitch("1", octave_shift=-1), 48)  # C3
        # Two octaves up
        self.assertEqual(self.generator.jianpu_to_midi_pitch("1", octave_shift=2), 84)  # C6

    def test_duration_to_musicxml_quarter(self):
        """Test quarter note duration."""
        duration, dots = self.generator.duration_to_musicxml(1.0)
        self.assertEqual(duration, 1)
        self.assertEqual(dots, 0)

    def test_duration_to_musicxml_eighth(self):
        """Test eighth note duration."""
        duration, dots = self.generator.duration_to_musicxml(0.5)
        self.assertEqual(duration, 2)
        self.assertEqual(dots, 0)

    def test_duration_to_musicxml_sixteenth(self):
        """Test sixteenth note duration."""
        duration, dots = self.generator.duration_to_musicxml(0.25)
        self.assertEqual(duration, 4)
        self.assertEqual(dots, 0)

    def test_duration_to_musicxml_dotted_quarter(self):
        """Test dotted quarter note."""
        duration, dots = self.generator.duration_to_musicxml(0.75)
        self.assertEqual(duration, 1)
        self.assertEqual(dots, 1)

    def test_duration_to_musicxml_half(self):
        """Test half note."""
        duration, dots = self.generator.duration_to_musicxml(2.0)
        self.assertEqual(duration, 2)
        self.assertEqual(dots, 0)

    def test_duration_to_musicxml_whole(self):
        """Test whole note."""
        duration, dots = self.generator.duration_to_musicxml(4.0)
        self.assertEqual(duration, 4)
        self.assertEqual(dots, 0)

    def test_duration_to_musicxml_invalid(self):
        """Test invalid duration defaults to quarter."""
        duration, dots = self.generator.duration_to_musicxml(0)
        self.assertEqual(duration, 1)
        self.assertEqual(dots, 0)

    def test_duration_to_musicxml_none(self):
        """Test None duration defaults to quarter."""
        duration, dots = self.generator.duration_to_musicxml(None)
        self.assertEqual(duration, 1)
        self.assertEqual(dots, 0)

    def test_create_note(self):
        """Test creating a note."""
        note_data = {
            "value": "1",
            "duration": 1.0,
            "octave_shift": 0,
        }
        n = self.generator.create_note(note_data)
        self.assertIsNotNone(n)
        self.assertEqual(n.pitch.midi, 60)

    def test_create_note_rest(self):
        """Test creating a rest."""
        note_data = {
            "value": "0",
            "duration": 1.0,
        }
        n = self.generator.create_note(note_data)
        self.assertIsNotNone(n)

    def test_create_note_with_type_rest(self):
        """Test creating rest using type field."""
        note_data = {
            "value": "1",
            "type": "rest",
            "duration": 1.0,
        }
        n = self.generator.create_note(note_data)
        self.assertIsNotNone(n)

    def test_create_note_invalid_value(self):
        """Test with invalid note value."""
        note_data = {
            "value": "invalid",
            "duration": 1.0,
        }
        n = self.generator.create_note(note_data)
        # Should use default (C4)
        self.assertEqual(n.pitch.midi, 60)

    def test_create_measure(self):
        """Test creating a measure."""
        notes = [
            {"value": "1", "duration": 1.0, "octave_shift": 0},
            {"value": "2", "duration": 1.0, "octave_shift": 0},
        ]
        time_signature = {"beat_count": 4, "beat_type": 4}
        m = self.generator.create_measure(notes, 1, time_signature)
        self.assertIsNotNone(m)

    def test_create_measure_no_time_signature(self):
        """Test creating measure without time signature."""
        notes = [
            {"value": "1", "duration": 1.0, "octave_shift": 0},
        ]
        m = self.generator.create_measure(notes, 1, None)
        self.assertIsNotNone(m)

    def test_generate(self):
        """Test generating full MusicXML."""
        parsed_data = {
            "title": "Test Song",
            "notes": [
                {"value": "1", "duration": 1.0, "octave_shift": 0, "bar_index": 0, "beat_in_bar": 0},
                {"value": "2", "duration": 1.0, "octave_shift": 0, "bar_index": 0, "beat_in_bar": 1},
            ],
            "time_signature": {"beat_count": 4, "beat_type": 4},
            "key_signature": None,
        }
        score = self.generator.generate(parsed_data)
        self.assertIsNotNone(score)

    def test_generate_no_title(self):
        """Test generating without title."""
        parsed_data = {
            "notes": [
                {"value": "1", "duration": 1.0, "octave_shift": 0, "bar_index": 0, "beat_in_bar": 0},
            ],
            "time_signature": None,
        }
        score = self.generator.generate(parsed_data)
        self.assertIsNotNone(score)

    def test_generate_with_output_path(self):
        """Test generating with output path."""
        parsed_data = {
            "title": "Test",
            "notes": [
                {"value": "1", "duration": 1.0, "octave_shift": 0, "bar_index": 0, "beat_in_bar": 0},
            ],
            "time_signature": None,
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "test.musicxml"
            score = self.generator.generate(parsed_data, str(output_path))
            self.assertTrue(output_path.exists())

    def test_generate_empty_notes(self):
        """Test generating with no notes."""
        parsed_data = {
            "title": "Empty",
            "notes": [],
            "time_signature": None,
        }
        # Should not raise exception
        score = self.generator.generate(parsed_data)
        self.assertIsNotNone(score)


class TestGenerateMusicXML(unittest.TestCase):
    """Test generate_musicxml convenience function."""

    def test_generate_musicxml(self):
        """Test generate_musicxml function."""
        parsed_data = {
            "title": "Test",
            "notes": [
                {"value": "1", "duration": 1.0, "octave_shift": 0, "bar_index": 0, "beat_in_bar": 0},
            ],
            "time_signature": None,
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "test.musicxml"
            score = generate_musicxml(parsed_data, str(output_path))
            self.assertIsNotNone(score)
            self.assertTrue(output_path.exists())


if __name__ == "__main__":
    unittest.main()
