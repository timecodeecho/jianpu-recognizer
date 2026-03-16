"""Tests for preprocessor module."""

import unittest
import numpy as np
import sys
from pathlib import Path
import tempfile
import cv2

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from modules.preprocessor import ImagePreprocessor, preprocess_image


class TestImagePreprocessor(unittest.TestCase):
    """Test ImagePreprocessor class."""

    def setUp(self):
        """Set up test fixtures."""
        self.preprocessor = ImagePreprocessor()
        # Create a test image
        self.test_image = np.zeros((100, 100, 3), dtype=np.uint8)
        # Add some content
        cv2.rectangle(self.test_image, (20, 20), (80, 80), (255, 255, 255), -1)
        cv2.rectangle(self.test_image, (30, 30), (70, 70), (0, 0, 0), -1)

    def test_init(self):
        """Test preprocessor initialization."""
        self.assertIsNotNone(self.preprocessor.denoise_kernel)

    def test_to_grayscale_color(self):
        """Test converting color image to grayscale."""
        gray = self.preprocessor.to_grayscale(self.test_image)
        self.assertEqual(len(gray.shape), 2)
        self.assertEqual(gray.shape[0], self.test_image.shape[0])
        self.assertEqual(gray.shape[1], self.test_image.shape[1])

    def test_to_grayscale_already_gray(self):
        """Test grayscale image stays grayscale."""
        gray = np.random.randint(0, 256, (100, 100), dtype=np.uint8)
        result = self.preprocessor.to_grayscale(gray)
        self.assertEqual(result.shape, gray.shape)

    def test_denoise(self):
        """Test denoising."""
        gray = self.preprocessor.to_grayscale(self.test_image)
        denoised = self.preprocessor.denoise(gray)
        self.assertEqual(denoised.shape, gray.shape)
        self.assertEqual(denoised.dtype, gray.dtype)

    def test_binarize(self):
        """Test binarization."""
        gray = np.random.randint(0, 256, (100, 100), dtype=np.uint8)
        binary = self.preprocessor.binarize(gray)
        self.assertEqual(binary.shape, gray.shape)
        # Binary image should only have 0 and 255
        unique_values = np.unique(binary)
        self.assertTrue(set(unique_values).issubset({0, 255}))

    def test_detect_tilt_angle_no_lines(self):
        """Test tilt detection on image with no lines."""
        # Create blank image
        blank = np.ones((100, 100), dtype=np.uint8) * 255
        angle = self.preprocessor.detect_tilt_angle(blank)
        self.assertEqual(angle, 0.0)

    def test_detect_tilt_angle_with_lines(self):
        """Test tilt detection on image with horizontal lines."""
        # Create image with horizontal line
        img = np.ones((100, 200), dtype=np.uint8) * 255
        cv2.line(img, (10, 50), (190, 50), 0, 2)
        angle = self.preprocessor.detect_tilt_angle(img)
        # Should detect near-horizontal line (angle near 0)
        self.assertIsInstance(angle, float)

    def test_correct_tilt_no_angle(self):
        """Test tilt correction with zero angle."""
        gray = np.random.randint(0, 256, (100, 100), dtype=np.uint8)
        result = self.preprocessor.correct_tilt(gray, 0.0)
        np.testing.assert_array_equal(result, gray)

    def test_correct_tilt_with_angle(self):
        """Test tilt correction with non-zero angle."""
        gray = np.random.randint(0, 256, (100, 100), dtype=np.uint8)
        result = self.preprocessor.correct_tilt(gray, 5.0)
        self.assertEqual(result.shape, gray.shape)

    def test_preprocess(self):
        """Test full preprocessing pipeline."""
        # Save temp image
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            temp_path = f.name
            cv2.imwrite(temp_path, self.test_image)

        try:
            gray, binary, tilt_angle = self.preprocessor.preprocess(temp_path)
            self.assertEqual(len(gray.shape), 2)
            self.assertEqual(binary.shape, gray.shape)
            self.assertIsInstance(tilt_angle, float)
        finally:
            Path(temp_path).unlink()

    def test_load_image(self):
        """Test loading image from file."""
        # Save temp image
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            temp_path = f.name
            cv2.imwrite(temp_path, self.test_image)

        try:
            img = self.preprocessor.load_image(temp_path)
            self.assertEqual(img.shape, self.test_image.shape)
        finally:
            Path(temp_path).unlink()

    def test_load_image_not_found(self):
        """Test loading non-existent image raises error."""
        with self.assertRaises(FileNotFoundError):
            self.preprocessor.load_image("/nonexistent/path.png")

    def test_save_image(self):
        """Test saving image to file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "output.png"
            img = np.ones((100, 100), dtype=np.uint8) * 255
            self.preprocessor.save_image(img, str(output_path))
            self.assertTrue(output_path.exists())


class TestPreprocessImage(unittest.TestCase):
    """Test preprocess_image convenience function."""

    def test_preprocess_image(self):
        """Test preprocess_image function."""
        # Create test image
        test_img = np.zeros((100, 100, 3), dtype=np.uint8)
        test_img[:, :] = (200, 200, 200)  # Light gray

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            temp_path = f.name
            cv2.imwrite(temp_path, test_img)

        try:
            result = preprocess_image(temp_path)
            self.assertIn("gray", result)
            self.assertIn("binary", result)
            self.assertIn("tilt_angle", result)
            self.assertEqual(result["gray"].shape, result["binary"].shape)
        finally:
            Path(temp_path).unlink()

    def test_preprocess_image_with_output_dir(self):
        """Test preprocess_image with output directory."""
        test_img = np.zeros((100, 100, 3), dtype=np.uint8)
        test_img[:, :] = (200, 200, 200)

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            temp_path = f.name
            cv2.imwrite(temp_path, test_img)

        with tempfile.TemporaryDirectory() as tmpdir:
            result = preprocess_image(temp_path, Path(tmpdir))
            self.assertIn("gray", result)

        Path(temp_path).unlink()


if __name__ == "__main__":
    unittest.main()
