"""Tests for symbol_parser module."""

import unittest
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from modules.symbol_parser import SymbolParser, parse_symbols


class TestSymbolParser(unittest.TestCase):
    """Test SymbolParser class."""

    def setUp(self):
        """Set up test fixtures."""
        self.parser = SymbolParser()

    def test_init(self):
        """Test parser initialization."""
        self.assertIsNotNone(self.parser)

    def test_calculate_distance(self):
        """Test distance calculation."""
        pos1 = (0, 0)
        pos2 = (3, 4)
        distance = self.parser.calculate_distance(pos1, pos2)
        self.assertAlmostEqual(distance, 5.0, places=5)

    def test_is_above(self):
        """Test checking if dot is above note."""
        dot_pos = (50, 40)
        note_pos = (50, 60)
        self.assertTrue(self.parser.is_above(dot_pos, note_pos))

    def test_is_above_not_above(self):
        """Test dot not above note."""
        dot_pos = (50, 80)
        note_pos = (50, 60)
        self.assertFalse(self.parser.is_above(dot_pos, note_pos))

    def test_is_below(self):
        """Test checking if dot is below note."""
        dot_pos = (50, 80)
        note_pos = (50, 60)
        self.assertTrue(self.parser.is_below(dot_pos, note_pos))

    def test_is_below_not_below(self):
        """Test dot not below note."""
        dot_pos = (50, 40)
        note_pos = (50, 60)
        self.assertFalse(self.parser.is_below(dot_pos, note_pos))

    def test_is_near(self):
        """Test checking if positions are near."""
        pos1 = (0, 0)
        pos2 = (10, 10)
        # Distance is ~14.14
        self.assertTrue(self.parser.is_near(pos1, pos2, threshold=20))
        self.assertFalse(self.parser.is_near(pos1, pos2, threshold=10))

    def test_associate_dots_to_notes(self):
        """Test associating dots to notes."""
        notes = [
            {"x": 50, "y": 50, "value": "1"},
            {"x": 100, "y": 50, "value": "2"},
        ]
        high_dots = [
            {"x": 50, "y": 40},  # Above note 1
        ]
        low_dots = [
            {"x": 100, "y": 60},  # Below note 2
        ]
        result = self.parser.associate_dots_to_notes(notes, high_dots, low_dots)
        self.assertEqual(result[0]["high_dots"], 1)
        self.assertEqual(result[1]["low_dots"], 1)
        self.assertEqual(result[0]["octave_shift"], 1)
        self.assertEqual(result[1]["octave_shift"], -1)

    def test_associate_dots_no_dots(self):
        """Test associating with no dots."""
        notes = [{"x": 50, "y": 50, "value": "1"}]
        result = self.parser.associate_dots_to_notes(notes, [], [])
        self.assertEqual(result[0]["high_dots"], 0)
        self.assertEqual(result[0]["low_dots"], 0)
        self.assertEqual(result[0]["octave_shift"], 0)

    def test_distinguish_slur_from_duration_line(self):
        """Test distinguishing slur from duration line."""
        lines = [
            {"x1": 40, "y1": 80, "x2": 60, "y2": 80, "length": 20, "angle": 0},  # Below note
        ]
        notes = [
            {"x": 50, "y": 60, "value": "1"},
        ]
        result = self.parser.distinguish_slur_from_duration_line(lines, notes)
        self.assertIn("duration_lines", result)
        self.assertIn("slurs", result)

    def test_distinguish_slur_between_notes(self):
        """Test slur connecting two notes."""
        lines = [
            {"x1": 40, "y1": 55, "x2": 140, "y2": 55, "length": 100, "angle": 0},
        ]
        notes = [
            {"x": 50, "y": 50, "value": "1"},
            {"x": 130, "y": 50, "value": "2"},
        ]
        result = self.parser.distinguish_slur_from_duration_line(lines, notes)
        # Line connecting two notes should be slur
        self.assertEqual(len(result["slurs"]), 1)

    def test_assign_duration_to_notes(self):
        """Test assigning duration to notes."""
        notes = [
            {"x": 50, "y": 50, "value": "1", "high_dots": 0, "low_dots": 0, "octave_shift": 0},
            {"x": 100, "y": 50, "value": "2", "high_dots": 0, "low_dots": 0, "octave_shift": 0},
        ]
        duration_lines = [
            {"x1": 45, "y1": 70, "x2": 55, "y2": 70, "length": 10},
        ]
        result = self.parser.assign_duration_to_notes(notes, duration_lines)
        self.assertEqual(result[0]["duration"], 0.5)  # Eighth note
        self.assertEqual(result[0]["duration_lines_count"], 1)
        self.assertEqual(result[1]["duration"], 1.0)  # Quarter note

    def test_assign_duration_two_lines(self):
        """Test assigning duration with two duration lines."""
        notes = [
            {"x": 50, "y": 50, "value": "1", "high_dots": 0, "low_dots": 0, "octave_shift": 0},
        ]
        duration_lines = [
            {"x1": 45, "y1": 70, "x2": 55, "y2": 70, "length": 10},
            {"x1": 45, "y1": 78, "x2": 55, "y2": 78, "length": 10},
        ]
        result = self.parser.assign_duration_to_notes(notes, duration_lines)
        self.assertEqual(result[0]["duration"], 0.25)  # Sixteenth note

    def test_assign_duration_no_lines(self):
        """Test assigning duration with no lines."""
        notes = [
            {"x": 50, "y": 50, "value": "1", "high_dots": 0, "low_dots": 0, "octave_shift": 0},
        ]
        result = self.parser.assign_duration_to_notes(notes, [])
        self.assertEqual(result[0]["duration"], 1.0)  # Quarter note

    def test_calculate_beat_position(self):
        """Test calculating beat position."""
        # Notes are in the same bar (no bar line between them)
        notes = [
            {"x": 50, "y": 50, "duration": 1.0},
            {"x": 80, "y": 50, "duration": 1.0},
            {"x": 110, "y": 50, "duration": 1.0},
        ]
        bar_lines = []  # No bar lines
        result = self.parser.calculate_beat_position(notes, bar_lines, beat_count=4)
        self.assertEqual(len(result), 3)
        self.assertEqual(result[0]["beat_in_bar"], 0)
        self.assertEqual(result[1]["beat_in_bar"], 1)
        self.assertEqual(result[2]["beat_in_bar"], 2)

    def test_calculate_beat_position_empty(self):
        """Test with empty notes."""
        result = self.parser.calculate_beat_position([], [], beat_count=4)
        self.assertEqual(len(result), 0)

    def test_detect_rhythm_patterns(self):
        """Test detecting rhythm patterns."""
        notes = [
            {"x": 50, "duration": 0.5, "beat_position": 0},
            {"x": 100, "duration": 0.5, "beat_position": 0.5},
        ]
        result = self.parser.detect_rhythm_patterns(notes)
        self.assertEqual(result[0]["rhythm_pattern"], "unknown")
        self.assertEqual(result[1]["rhythm_pattern"], "running")

    def test_detect_rhythm_patterns_eighth_sixteenth(self):
        """Test detecting eighth-sixteenth pattern."""
        notes = [
            {"x": 50, "duration": 0.5, "beat_position": 0},
            {"x": 100, "duration": 0.25, "beat_position": 0.5},
        ]
        result = self.parser.detect_rhythm_patterns(notes)
        self.assertEqual(result[1]["rhythm_pattern"], "eighth_sixteenth")

    def test_detect_rhythm_patterns_single_note(self):
        """Test with single note - function returns unchanged list."""
        notes = [
            {"x": 50, "duration": 1.0, "beat_position": 0},
        ]
        # With single note, function returns the original list unchanged
        result = self.parser.detect_rhythm_patterns(notes)
        # No rhythm_pattern field added when < 2 notes
        self.assertNotIn("rhythm_pattern", result[0])

    def test_process(self):
        """Test full symbol parsing pipeline."""
        ocr_results = {
            "numbers": [
                {"value": "1", "bbox": [[10, 50], [30, 50], [30, 70], [10, 70]], "confidence": 0.9},
                {"value": "2", "bbox": [[50, 50], [70, 50], [70, 70], [50, 70]], "confidence": 0.9},
            ],
            "time_signature": {"beat_count": 4, "beat_type": 4},
            "key_signature": None,
            "title": "Test",
        }
        geometry_results = {
            "high_note_dots": [],
            "low_note_dots": [],
            "duration_lines": [],
            "slurs": [],
            "bar_lines": [],
        }
        result = self.parser.process(ocr_results, geometry_results)
        self.assertIn("notes", result)
        self.assertIn("duration_lines", result)
        self.assertIn("slurs", result)
        self.assertIn("bar_lines", result)
        self.assertIn("time_signature", result)


class TestParseSymbols(unittest.TestCase):
    """Test parse_symbols convenience function."""

    def test_parse_symbols(self):
        """Test parse_symbols function."""
        ocr_results = {
            "numbers": [
                {"value": "1", "bbox": [[10, 50], [30, 50], [30, 70], [10, 70]], "confidence": 0.9},
            ],
            "time_signature": None,
            "key_signature": None,
            "title": None,
        }
        geometry_results = {
            "high_note_dots": [],
            "low_note_dots": [],
            "duration_lines": [],
            "slurs": [],
            "bar_lines": [],
        }
        result = parse_symbols(ocr_results, geometry_results)
        self.assertIn("notes", result)


if __name__ == "__main__":
    unittest.main()
