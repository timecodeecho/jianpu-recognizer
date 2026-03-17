"""Stage 0: Watermark removal using HSV color filtering.

This stage removes watermarks from jianpu images by filtering out
light-colored pixels (high Value in HSV) while keeping dark notation content.

Output: Clean image with black notation on white background
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Optional, Tuple
from dataclasses import dataclass


@dataclass
class WatermarkRemovalResult:
    """Result of watermark removal."""
    clean_image: np.ndarray  # BGR image
    had_watermark: bool
    original_image: Optional[np.ndarray] = None


class WatermarkRemover:
    """Handles watermark removal using HSV color filtering."""

    # HSV thresholds for black/dark content
    # H: 0-180, S: 0-255, V: 0-255
    # Keep pixels with low value (dark) and low saturation (grayscale)
    DEFAULT_LOWER_BLACK = np.array([0, 0, 0])
    DEFAULT_UPPER_BLACK = np.array([180, 255, 160])  # V threshold

    def __init__(self,
                 lower_black: Optional[np.ndarray] = None,
                 upper_black: Optional[np.ndarray] = None):
        """Initialize watermark remover.

        Args:
            lower_black: Lower HSV bound for dark pixels
            upper_black: Upper HSV bound for dark pixels
        """
        self.lower_black = lower_black or self.DEFAULT_LOWER_BLACK
        self.upper_black = upper_black or self.DEFAULT_UPPER_BLACK

    def remove_watermark(self, img: np.ndarray) -> np.ndarray:
        """Remove watermark using HSV color filtering.

        Args:
            img: Input color image (BGR).

        Returns:
            Cleaned image with only black notation on white background.
        """
        # Convert to HSV
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

        # Create mask for black/dark pixels (notation content)
        mask = cv2.inRange(hsv, self.lower_black, self.upper_black)

        # Create result: black notation on white background
        # Where mask is white (255) = keep as black (0)
        # Where mask is black (0) = make white (255)
        result = np.where(mask[:, :, np.newaxis] == 255, 0, 255).astype(np.uint8)
        result = cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)

        # Apply morphological operations to repair broken strokes
        gray = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        _, binary = cv2.threshold(blurred, 100, 255, cv2.THRESH_BINARY)

        # Erode to thicken black strokes
        kernel = np.ones((2, 2), np.uint8)
        thickened = cv2.erode(binary, kernel, iterations=1)

        # Closing to fill small white holes
        final_binary = cv2.morphologyEx(thickened, cv2.MORPH_CLOSE, kernel)

        result = cv2.cvtColor(final_binary, cv2.COLOR_GRAY2BGR)
        return result

    def process(self, img: np.ndarray) -> WatermarkRemovalResult:
        """Process image to remove watermark.

        Args:
            img: Input color image (BGR).

        Returns:
            WatermarkRemovalResult with cleaned image and metadata.
        """
        clean_image = self.remove_watermark(img)

        # Check if there was significant content
        gray = cv2.cvtColor(clean_image, cv2.COLOR_BGR2GRAY)
        non_white_pixels = cv2.countNonZero(gray)
        total_pixels = gray.shape[0] * gray.shape[1]
        had_watermark = non_white_pixels > (total_pixels * 0.01)

        return WatermarkRemovalResult(
            clean_image=clean_image,
            had_watermark=had_watermark,
            original_image=img.copy()
        )

    def save_result(self, img: np.ndarray, output_path: Path) -> None:
        """Save processed image.

        Args:
            img: Image to save.
            output_path: Output file path.
        """
        cv2.imwrite(str(output_path), img)


def remove_watermark(img: np.ndarray,
                    output_path: Optional[Path] = None) -> WatermarkRemovalResult:
    """Convenience function to remove watermark from image.

    Args:
        img: Input image (BGR).
        output_path: Optional path to save result.

    Returns:
        WatermarkRemovalResult containing cleaned image and metadata.
    """
    remover = WatermarkRemover()
    result = remover.process(img)

    if output_path:
        remover.save_result(result.clean_image, output_path)

    return result
