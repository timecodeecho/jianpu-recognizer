"""Tests for config module."""

import unittest
from pathlib import Path
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import config


class TestConfig(unittest.TestCase):
    """Test configuration settings."""

    def test_image_extensions(self):
        """Test image extensions are valid."""
        self.assertIsInstance(config.IMAGE_EXTENSIONS, set)
        self.assertIn(".png", config.IMAGE_EXTENSIONS)
        self.assertIn(".jpg", config.IMAGE_EXTENSIONS)
        self.assertIn(".jpeg", config.IMAGE_EXTENSIONS)
        self.assertIn(".bmp", config.IMAGE_EXTENSIONS)

    def test_min_image_size(self):
        """Test minimum image size is valid."""
        self.assertIsInstance(config.MIN_IMAGE_SIZE, tuple)
        self.assertEqual(len(config.MIN_IMAGE_SIZE), 2)
        self.assertGreater(config.MIN_IMAGE_SIZE[0], 0)
        self.assertGreater(config.MIN_IMAGE_SIZE[1], 0)

    def test_preprocessing_settings(self):
        """Test preprocessing settings."""
        self.assertIn(config.GRAYSCALE_METHOD, ["luminance", "average", "opencv"])
        self.assertIsInstance(config.DENOISE_KERNEL_SIZE, int)
        self.assertGreater(config.DENOISE_KERNEL_SIZE, 0)
        self.assertIsInstance(config.OTSU_THRESHOLD, bool)
        self.assertIsInstance(config.ADAPTIVE_BLOCK_SIZE, int)
        self.assertGreater(config.ADAPTIVE_BLOCK_SIZE, 0)
        self.assertEqual(config.ADAPTIVE_BLOCK_SIZE % 2, 1)  # Must be odd

    def test_tilt_correction_settings(self):
        """Test tilt correction settings."""
        self.assertIsInstance(config.HOUGH_THRESHOLD, int)
        self.assertGreater(config.HOUGH_THRESHOLD, 0)
        self.assertIsInstance(config.HOUGH_MIN_LINE_LENGTH, int)
        self.assertGreater(config.HOUGH_MIN_LINE_LENGTH, 0)
        self.assertIsInstance(config.HOUGH_MAX_LINE_GAP, int)
        self.assertGreaterEqual(config.HOUGH_MAX_LINE_GAP, 0)
        self.assertIsInstance(config.HOUGH_ANGLE_TOLERANCE, (int, float))
        self.assertGreaterEqual(config.HOUGH_ANGLE_TOLERANCE, 0)

    def test_ocr_settings(self):
        """Test OCR settings."""
        self.assertIsInstance(config.OCR_USE_ANGLE_CLS, bool)
        self.assertIsInstance(config.OCR_DET_DB_THRESHOLD, (int, float))
        self.assertGreaterEqual(config.OCR_DET_DB_THRESHOLD, 0)
        self.assertIsInstance(config.OCR_NUMBER_CLASSES, list)
        self.assertIn("1", config.OCR_NUMBER_CLASSES)
        self.assertIn("7", config.OCR_NUMBER_CLASSES)
        self.assertIn("0", config.OCR_NUMBER_CLASSES)  # Rest

    def test_geometry_detection_settings(self):
        """Test geometry detection settings."""
        # High note dots
        self.assertLessEqual(config.HIGH_NOTE_DOT_MIN_RADIUS,
                            config.HIGH_NOTE_DOT_MAX_RADIUS)
        # Low note dots
        self.assertLessEqual(config.LOW_NOTE_DOT_MIN_RADIUS,
                            config.LOW_NOTE_DOT_MAX_RADIUS)
        # Duration lines
        self.assertLessEqual(config.DURATION_LINE_MIN_LENGTH,
                            config.DURATION_LINE_MAX_LENGTH)
        # Slurs
        self.assertLessEqual(config.SLUR_MIN_LENGTH,
                            config.SLUR_MAX_LENGTH)
        # Bar lines
        self.assertGreater(config.BAR_LINE_MIN_LENGTH, 0)

    def test_jianpu_to_pitch_mapping(self):
        """Test jianpu to pitch mapping."""
        self.assertIsInstance(config.JIANPU_TO_PITCH, dict)
        self.assertEqual(config.JIANPU_TO_PITCH["1"], "C4")
        self.assertEqual(config.JIANPU_TO_PITCH["2"], "D4")
        self.assertEqual(config.JIANPU_TO_PITCH["7"], "B4")
        self.assertIsNone(config.JIANPU_TO_PITCH["0"])  # Rest

    def test_default_time_signature(self):
        """Test default time signature."""
        self.assertIn(config.DEFAULT_BEAT_COUNT, [2, 3, 4, 6, 9, 12])
        self.assertIn(config.DEFAULT_BEAT_TYPE, [2, 4, 8, 16])

    def test_musicxml_settings(self):
        """Test MusicXML settings."""
        self.assertIsInstance(config.MUSICXML_DIVISIONS, int)
        self.assertGreater(config.MUSICXML_DIVISIONS, 0)
        self.assertIsInstance(config.DEFAULT_TEMPO, (int, float))
        self.assertGreater(config.DEFAULT_TEMPO, 0)

    def test_debug_settings(self):
        """Test debug settings."""
        self.assertIsInstance(config.DEBUG, bool)
        self.assertIsInstance(config.SAVE_INTERMEDIATE, bool)


if __name__ == "__main__":
    unittest.main()
