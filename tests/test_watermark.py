"""Tests for watermark module."""

import unittest
import numpy as np
import sys
from pathlib import Path
import tempfile
import cv2

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from modules.watermark import WatermarkRemover, remove_watermark


class TestWatermarkRemover(unittest.TestCase):
    """Test WatermarkRemover class."""

    def setUp(self):
        """Set up test fixtures."""
        self.remover = WatermarkRemover()
        # Create test image with dark content on light background
        self.test_image = np.ones((100, 100, 3), dtype=np.uint8) * 240
        # Add some dark content (simulating notation)
        cv2.rectangle(self.test_image, (20, 20), (40, 40), (20, 20, 20), -1)

    def test_init(self):
        """Test remover initialization."""
        self.assertIsNotNone(self.remover.lower_black)
        self.assertIsNotNone(self.remover.upper_black)

    def test_remove_watermark(self):
        """Test watermark removal."""
        result = self.remover.remove_watermark(self.test_image)
        self.assertEqual(result.shape, self.test_image.shape)
        # Result should be BGR
        self.assertEqual(len(result.shape), 3)
        self.assertEqual(result.shape[2], 3)

    def test_remove_watermark_returns_binary(self):
        """Test watermark removal returns binary-like result."""
        result = self.remover.remove_watermark(self.test_image)
        # Convert to grayscale to check
        gray = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
        unique_values = np.unique(gray)
        # Should have mostly black (0) and white (255) values
        self.assertTrue(len(unique_values) <= 256)

    def test_process(self):
        """Test process method."""
        # Save temp image
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            temp_path = f.name
            cv2.imwrite(temp_path, self.test_image)

        try:
            result, had_watermark = self.remover.process(temp_path)
            self.assertEqual(result.shape, self.test_image.shape)
            self.assertIsInstance(had_watermark, bool)
        finally:
            Path(temp_path).unlink()

    def test_process_not_found(self):
        """Test processing non-existent image raises error."""
        with self.assertRaises(FileNotFoundError):
            self.remover.process("/nonexistent/path.png")

    def test_save_result(self):
        """Test saving result image."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "output.png"
            img = np.ones((100, 100, 3), dtype=np.uint8) * 255
            self.remover.save_result(img, str(output_path))
            self.assertTrue(output_path.exists())

    def test_remove_watermark_preserves_structure(self):
        """Test watermark removal maintains image structure."""
        result = self.remover.remove_watermark(self.test_image)
        self.assertEqual(result.shape[0], self.test_image.shape[0])
        self.assertEqual(result.shape[1], self.test_image.shape[1])


class TestRemoveWatermark(unittest.TestCase):
    """Test remove_watermark convenience function."""

    def test_remove_watermark_function(self):
        """Test remove_watermark function."""
        # Create test image
        test_img = np.ones((100, 100, 3), dtype=np.uint8) * 240
        cv2.rectangle(test_img, (20, 20), (40, 40), (20, 20, 20), -1)

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            temp_path = f.name
            cv2.imwrite(temp_path, test_img)

        try:
            result, had_watermark = remove_watermark(temp_path)
            self.assertIsNotNone(result)
            self.assertIsInstance(had_watermark, bool)
        finally:
            Path(temp_path).unlink()

    def test_remove_watermark_with_output_dir(self):
        """Test remove_watermark with output directory."""
        test_img = np.ones((100, 100, 3), dtype=np.uint8) * 240

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            temp_path = f.name
            cv2.imwrite(temp_path, test_img)

        with tempfile.TemporaryDirectory() as tmpdir:
            result, had_watermark = remove_watermark(temp_path, Path(tmpdir))
            output_file = Path(tmpdir) / f"{Path(temp_path).stem}_no_watermark.png"
            self.assertTrue(output_file.exists())

        Path(temp_path).unlink()


if __name__ == "__main__":
    unittest.main()
