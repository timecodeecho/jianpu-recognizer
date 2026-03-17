"""Stage 1: Basic symbol detection.

This stage detects basic symbols from cleaned jianpu image:
- Numbers (1-7, 0 for rest)
- High note dots (above numbers)
- Low note dots (below numbers)
- Duration lines (below numbers)
- Bar lines (vertical lines)

Output: List of detected symbols with positions
Debug overlay: stage1_symbols.png with color-coded annotations
"""

import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass

# Debug overlay colors (BGR format)
COLOR_NUMBER = (0, 0, 255)       # Red - numbers
COLOR_HIGH_DOT = (255, 0, 0)     # Blue - high dots
COLOR_LOW_DOT = (255, 255, 0)    # Cyan - low dots
COLOR_DURATION = (0, 255, 0)      # Green - duration lines
COLOR_BAR = (255, 0, 255)        # Magenta - bar lines


@dataclass
class SymbolDetectionResult:
    """Result of symbol detection."""
    numbers: List[Dict]           # Detected numbers 1-7, 0
    high_dots: List[Dict]        # High note dots
    low_dots: List[Dict]          # Low note dots
    duration_lines: List[Dict]    # Duration lines
    bar_lines: List[Dict]         # Bar lines


class SymbolDetector:
    """Detects basic jianpu symbols from binary image."""

    def __init__(self):
        """Initialize symbol detector."""
        # Import local modules
        from .ocr_recognizer import recognize_from_image
        from .geometry_detector import GeometryDetector
        self._recognize_from_image = recognize_from_image
        self._geometry = GeometryDetector()

    def detect_numbers(self, img: np.ndarray) -> List[Dict]:
        """Detect note numbers (1-7, 0) using OCR.

        Args:
            img: Input image (BGR or grayscale).

        Returns:
            List of detected number dicts with value, bbox, confidence.
        """
        results = self._recognize_from_image(img)
        return results.get("numbers", [])

    def detect_high_dots(self, binary_img: np.ndarray, numbers: List[Dict]) -> List[Dict]:
        """Detect high note dots (above numbers).

        Args:
            binary_img: Binary image.
            numbers: Detected numbers for guided search.

        Returns:
            List of high dot dicts.
        """
        high_dots = []
        for num in numbers:
            bbox = num.get("bbox")
            if bbox is None:
                continue
            dot = self._geometry.detect_high_note_dots_near_number(binary_img, bbox)
            if dot:
                high_dots.append(dot)
        return high_dots

    def detect_low_dots(self, binary_img: np.ndarray, numbers: List[Dict]) -> List[Dict]:
        """Detect low note dots (below numbers).

        Args:
            binary_img: Binary image.
            numbers: Detected numbers for guided search.

        Returns:
            List of low dot dicts.
        """
        low_dots = []
        for num in numbers:
            bbox = num.get("bbox")
            if bbox is None:
                continue
            dot = self._geometry.detect_low_note_dots_near_number(binary_img, bbox)
            if dot:
                low_dots.append(dot)
        return low_dots

    def detect_duration_lines(self, binary_img: np.ndarray, numbers: List[Dict]) -> List[Dict]:
        """Detect duration lines (below numbers).

        Args:
            binary_img: Binary image.
            numbers: Detected numbers for guided search.

        Returns:
            List of duration line dicts.
        """
        duration_lines = []
        for num in numbers:
            bbox = num.get("bbox")
            if bbox is None:
                continue
            lines = self._geometry.detect_duration_lines_near_number(binary_img, bbox)
            duration_lines.extend(lines)
        return duration_lines

    def detect_bar_lines(self, binary_img: np.ndarray, numbers: List[Dict]) -> List[Dict]:
        """Detect bar lines (vertical lines between notes).

        Args:
            binary_img: Binary image.
            numbers: Detected numbers for guided search.

        Returns:
            List of bar line dicts.
        """
        return self._geometry.detect_bar_lines_near_numbers(binary_img, numbers)

    def process(self, img: np.ndarray) -> SymbolDetectionResult:
        """Full symbol detection pipeline.

        Args:
            img: Input image (BGR or grayscale).

        Returns:
            SymbolDetectionResult containing all detected symbols.
        """
        # Convert to grayscale if needed
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img

        # Binarize if needed
        if len(gray.shape) == 3:
            gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)

        # Step 1: Detect numbers via OCR
        numbers = self.detect_numbers(img)

        # Step 2: Detect geometric symbols (guided by numbers)
        high_dots = self.detect_high_dots(binary, numbers)
        low_dots = self.detect_low_dots(binary, numbers)
        duration_lines = self.detect_duration_lines(binary, numbers)
        bar_lines = self.detect_bar_lines(binary, numbers)

        return SymbolDetectionResult(
            numbers=numbers,
            high_dots=high_dots,
            low_dots=low_dots,
            duration_lines=duration_lines,
            bar_lines=bar_lines
        )

    def create_debug_overlay(self, img: np.ndarray, result: SymbolDetectionResult) -> np.ndarray:
        """Create debug overlay with color-coded symbols.

        Args:
            img: Input image (BGR).
            result: Symbol detection result.

        Returns:
            Debug overlay image.
        """
        # Convert to color if grayscale
        if len(img.shape) == 2:
            overlay = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        else:
            overlay = img.copy()

        # Draw numbers (RED boxes)
        for num in result.numbers:
            bbox = num.get("bbox", [])
            if len(bbox) >= 4:
                pts = np.array(bbox, np.int32)
                cv2.polylines(overlay, [pts], True, COLOR_NUMBER, 2)
                cx = int(sum(p[0] for p in bbox) / 4)
                cy = int(sum(p[1] for p in bbox) / 4)
                cv2.putText(overlay, str(num.get("value", "?")), (cx - 5, cy + 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_NUMBER, 2)

        # Draw high dots (BLUE circles)
        for dot in result.high_dots:
            center = (int(dot["x"]), int(dot["y"]))
            radius = int(dot.get("radius", 5))
            cv2.circle(overlay, center, radius, COLOR_HIGH_DOT, 2)

        # Draw low dots (CYAN circles)
        for dot in result.low_dots:
            center = (int(dot["x"]), int(dot["y"]))
            radius = int(dot.get("radius", 5))
            cv2.circle(overlay, center, radius, COLOR_LOW_DOT, 2)

        # Draw duration lines (GREEN lines)
        for line in result.duration_lines:
            pt1 = (int(line["x1"]), int(line["y1"]))
            pt2 = (int(line["x2"]), int(line["y2"]))
            cv2.line(overlay, pt1, pt2, COLOR_DURATION, 2)

        # Draw bar lines (MAGENTA lines)
        for line in result.bar_lines:
            pt1 = (int(line["x1"]), int(line["y1"]))
            pt2 = (int(line["x2"]), int(line["y2"]))
            cv2.line(overlay, pt1, pt2, COLOR_BAR, 2)

        return overlay

    def save_debug_overlay(self, img: np.ndarray, result: SymbolDetectionResult,
                          output_path: Path) -> None:
        """Save debug overlay image.

        Args:
            img: Input image.
            result: Symbol detection result.
            output_path: Output file path.
        """
        overlay = self.create_debug_overlay(img, result)
        cv2.imwrite(str(output_path), overlay)


def detect_symbols(img: np.ndarray,
                   output_path: Optional[Path] = None) -> SymbolDetectionResult:
    """Convenience function to detect jianpu symbols.

    Args:
        img: Input image (BGR or grayscale).
        output_path: Optional path to save debug overlay.

    Returns:
        SymbolDetectionResult containing all detected symbols.
    """
    detector = SymbolDetector()
    result = detector.process(img)

    if output_path:
        detector.save_debug_overlay(img, result, output_path)

    return result
