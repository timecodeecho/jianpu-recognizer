"""Tests for main module."""

import unittest
from unittest import mock
import sys
from pathlib import Path
import tempfile
import cv2
import numpy as np

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import main


class TestMain(unittest.TestCase):
    """Test main module functions."""

    def test_validate_input_file_not_found(self):
        """Test validation with non-existent file."""
        result = main.validate_input("/nonexistent/path.jpg")
        self.assertFalse(result)

    def test_validate_input_valid_file(self):
        """Test validation with valid image file."""
        # Create temp image
        test_img = np.ones((100, 100, 3), dtype=np.uint8) * 255
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            temp_path = f.name
            cv2.imwrite(temp_path, test_img)

        try:
            result = main.validate_input(temp_path)
            self.assertTrue(result)
        finally:
            Path(temp_path).unlink()

    def test_validate_input_unsupported_format(self):
        """Test validation with unsupported format."""
        with tempfile.NamedTemporaryFile(suffix=".gif", delete=False) as f:
            temp_path = f.name
            # Write some content
            with open(temp_path, 'wb') as f:
                f.write(b"fake gif content")

        try:
            result = main.validate_input(temp_path)
            self.assertFalse(result)
        finally:
            Path(temp_path).unlink()

    def test_validate_input_jpg(self):
        """Test validation with JPG file."""
        test_img = np.ones((100, 100, 3), dtype=np.uint8) * 255
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
            temp_path = f.name
            cv2.imwrite(temp_path, test_img)

        try:
            result = main.validate_input(temp_path)
            self.assertTrue(result)
        finally:
            Path(temp_path).unlink()

    def test_validate_input_jpeg(self):
        """Test validation with JPEG file."""
        test_img = np.ones((100, 100, 3), dtype=np.uint8) * 255
        with tempfile.NamedTemporaryFile(suffix=".jpeg", delete=False) as f:
            temp_path = f.name
            cv2.imwrite(temp_path, test_img)

        try:
            result = main.validate_input(temp_path)
            self.assertTrue(result)
        finally:
            Path(temp_path).unlink()

    def test_validate_input_bmp(self):
        """Test validation with BMP file."""
        test_img = np.ones((100, 100, 3), dtype=np.uint8) * 255
        with tempfile.NamedTemporaryFile(suffix=".bmp", delete=False) as f:
            temp_path = f.name
            cv2.imwrite(temp_path, test_img)

        try:
            result = main.validate_input(temp_path)
            self.assertTrue(result)
        finally:
            Path(temp_path).unlink()


class TestParseArgs(unittest.TestCase):
    """Test argument parsing."""

    def test_parse_args_basic(self):
        """Test basic argument parsing."""
        test_args = ["main.py", "input.jpg"]
        with mock.patch("sys.argv", test_args):
            args = main.parse_args()
            self.assertEqual(args.input, "input.jpg")
            self.assertEqual(args.output_dir, "./output")

    def test_parse_args_with_output_dir(self):
        """Test parsing with output directory."""
        test_args = ["main.py", "input.jpg", "--output-dir", "./custom_output"]
        with mock.patch("sys.argv", test_args):
            args = main.parse_args()
            self.assertEqual(args.output_dir, "./custom_output")

    def test_parse_args_with_short_output_dir(self):
        """Test parsing with short output dir flag."""
        test_args = ["main.py", "input.jpg", "-o", "./output"]
        with mock.patch("sys.argv", test_args):
            args = main.parse_args()
            self.assertEqual(args.output_dir, "./output")

    def test_parse_args_no_tilt_correction(self):
        """Test parsing with no tilt correction flag."""
        test_args = ["main.py", "input.jpg", "--no-tilt-correction"]
        with mock.patch("sys.argv", test_args):
            args = main.parse_args()
            self.assertTrue(args.no_tilt_correction)

    def test_parse_args_gpu(self):
        """Test parsing with GPU flag."""
        test_args = ["main.py", "input.jpg", "--gpu"]
        with mock.patch("sys.argv", test_args):
            args = main.parse_args()
            self.assertTrue(args.gpu)

    def test_parse_args_visualize(self):
        """Test parsing with visualize flag."""
        test_args = ["main.py", "input.jpg", "--visualize"]
        with mock.patch("sys.argv", test_args):
            args = main.parse_args()
            self.assertTrue(args.visualize)

    def test_parse_args_visualize_short(self):
        """Test parsing with short visualize flag."""
        test_args = ["main.py", "input.jpg", "-v"]
        with mock.patch("sys.argv", test_args):
            args = main.parse_args()
            self.assertTrue(args.visualize)

    def test_parse_args_verbose(self):
        """Test parsing with verbose flag."""
        test_args = ["main.py", "input.jpg", "--verbose"]
        with mock.patch("sys.argv", test_args):
            args = main.parse_args()
            self.assertTrue(args.verbose)


if __name__ == "__main__":
    unittest.main()
