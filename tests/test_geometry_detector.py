"""Tests for geometry_detector module."""

import unittest
import numpy as np
import sys
from pathlib import Path
import cv2

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from modules.geometry_detector import GeometryDetector, detect_geometry


class TestGeometryDetector(unittest.TestCase):
    """Test GeometryDetector class."""

    def setUp(self):
        """Set up test fixtures."""
        self.detector = GeometryDetector()
        # Create test binary image
        self.binary_img = np.ones((200, 300), dtype=np.uint8) * 255
        # Add some content - circles (dots)
        cv2.circle(self.binary_img, (50, 50), 5, 0, -1)
        cv2.circle(self.binary_img, (100, 150), 5, 0, -1)
        # Add lines
        cv2.line(self.binary_img, (50, 80), (80, 80), 0, 2)  # horizontal
        cv2.line(self.binary_img, (150, 50), (150, 150), 0, 2)  # vertical

    def test_init(self):
        """Test detector initialization."""
        self.assertIsNotNone(self.detector)

    def test_detect_circles(self):
        """Test detecting circles."""
        circles = self.detector.detect_circles(self.binary_img, 3, 10)
        self.assertIsInstance(circles, list)

    def test_detect_high_note_dots(self):
        """Test detecting high note dots."""
        dots = self.detector.detect_high_note_dots(self.binary_img)
        self.assertIsInstance(dots, list)

    def test_detect_low_note_dots(self):
        """Test detecting low note dots."""
        dots = self.detector.detect_low_note_dots(self.binary_img)
        self.assertIsInstance(dots, list)

    def test_detect_lines(self):
        """Test detecting lines."""
        lines = self.detect_lines = self.detector.detect_lines(
            self.binary_img, 10, 200, 2
        )
        self.assertIsInstance(lines, list)

    def test_detect_duration_lines(self):
        """Test detecting duration lines."""
        lines = self.detector.detect_duration_lines(self.binary_img)
        self.assertIsInstance(lines, list)

    def test_detect_slurs(self):
        """Test detecting slurs."""
        slurs = self.detector.detect_slurs(self.binary_img)
        self.assertIsInstance(slurs, list)

    def test_detect_bar_lines(self):
        """Test detecting bar lines."""
        lines = self.detector.detect_bar_lines(self.binary_img)
        self.assertIsInstance(lines, list)

    def test_get_local_region(self):
        """Test extracting local region."""
        region, x_offset, y_offset = self.detector.get_local_region(
            50, 50, self.binary_img, search_radius=20
        )
        self.assertIsNotNone(region)
        self.assertIsInstance(x_offset, int)
        self.assertIsInstance(y_offset, int)

    def test_detect_high_note_dots_near_number(self):
        """Test detecting high dots near number."""
        bbox = np.array([[10, 40], [30, 40], [30, 60], [10, 60]])
        result = self.detector.detect_high_note_dots_near_number(self.binary_img, bbox)
        # May be None if no dot found in region

    def test_detect_low_note_dots_near_number(self):
        """Test detecting low dots near number."""
        bbox = np.array([[10, 40], [30, 40], [30, 60], [10, 60]])
        result = self.detector.detect_low_note_dots_near_number(self.binary_img, bbox)
        # May be None if no dot found

    def test_detect_duration_lines_by_projection(self):
        """Test detecting duration lines by projection."""
        bbox = np.array([[50, 50], [70, 50], [70, 70], [50, 70]])
        lines = self.detector.detect_duration_lines_by_projection(self.binary_img, bbox)
        self.assertIsInstance(lines, list)

    def test_detect_duration_lines_near_number(self):
        """Test detecting duration lines near number."""
        bbox = np.array([[50, 50], [70, 50], [70, 70], [50, 70]])
        lines = self.detector.detect_duration_lines_near_number(self.binary_img, bbox)
        self.assertIsInstance(lines, list)

    def test_merge_overlapping_lines(self):
        """Test merging overlapping lines."""
        lines = [
            {"x1": 10, "y1": 50, "x2": 30, "y2": 50, "length": 20, "angle": 0},
            {"x1": 25, "y1": 50, "x2": 45, "y2": 50, "length": 20, "angle": 0},
        ]
        merged = self.detector.merge_overlapping_lines(lines, y_threshold=3)
        self.assertIsInstance(merged, list)

    def test_merge_overlapping_lines_empty(self):
        """Test merging empty lines list."""
        merged = self.detector.merge_overlapping_lines([])
        self.assertEqual(len(merged), 0)

    def test_detect_bar_lines_near_numbers(self):
        """Test detecting bar lines near numbers."""
        numbers = [
            {"value": "1", "bbox": [[10, 50], [30, 50], [30, 70], [10, 70]]},
            {"value": "2", "bbox": [[50, 50], [70, 50], [70, 70], [50, 70]]},
        ]
        bar_lines = self.detector.detect_bar_lines_near_numbers(self.binary_img, numbers)
        self.assertIsInstance(bar_lines, list)

    def test_detect_bar_lines_near_numbers_empty(self):
        """Test with empty numbers list."""
        bar_lines = self.detector.detect_bar_lines_near_numbers(self.binary_img, [])
        self.assertEqual(len(bar_lines), 0)

    def test_process_without_ocr(self):
        """Test full process without OCR guidance."""
        result = self.detector.process(self.binary_img)
        self.assertIn("high_note_dots", result)
        self.assertIn("low_note_dots", result)
        self.assertIn("duration_lines", result)
        self.assertIn("slurs", result)
        self.assertIn("bar_lines", result)

    def test_process_with_ocr(self):
        """Test process with OCR guidance."""
        ocr_numbers = [
            {"value": "1", "bbox": [[10, 50], [30, 50], [30, 70], [10, 70]]},
        ]
        result = self.detector.process(self.binary_img, ocr_numbers)
        self.assertIn("high_note_dots", result)
        self.assertIn("low_note_dots", result)
        self.assertIn("duration_lines", result)

    def test_create_debug_overlay(self):
        """Test creating debug overlay."""
        ocr_numbers = [
            {"value": "1", "bbox": [[10, 50], [30, 50], [30, 70], [10, 70]]},
        ]
        geometry = {
            "high_note_dots": [],
            "low_note_dots": [],
            "duration_lines": [],
            "bar_lines": [],
        }
        overlay = self.detector.create_debug_overlay(self.binary_img, ocr_numbers, geometry)
        self.assertIsNotNone(overlay)

    def test_visualize_detection(self):
        """Test visualization."""
        geometry = {
            "high_note_dots": [],
            "low_note_dots": [],
            "duration_lines": [],
            "slurs": [],
            "bar_lines": [],
        }
        vis = self.detector.visualize_detection(self.binary_img, geometry)
        self.assertIsNotNone(vis)


class TestDetectGeometry(unittest.TestCase):
    """Test detect_geometry convenience function."""

    def test_detect_geometry(self):
        """Test detect_geometry function."""
        binary_img = np.ones((100, 100), dtype=np.uint8) * 255
        result = detect_geometry(binary_img)
        self.assertIn("high_note_dots", result)
        self.assertIn("low_note_dots", result)
        self.assertIn("duration_lines", result)

    def test_detect_geometry_with_ocr(self):
        """Test detect_geometry with OCR numbers."""
        binary_img = np.ones((100, 100), dtype=np.uint8) * 255
        ocr_numbers = [
            {"value": "1", "bbox": [[10, 10], [30, 10], [30, 30], [10, 30]]},
        ]
        result = detect_geometry(binary_img, ocr_numbers)
        self.assertIn("high_note_dots", result)


if __name__ == "__main__":
    unittest.main()
