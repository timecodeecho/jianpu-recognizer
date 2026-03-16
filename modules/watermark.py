"""Watermark removal module using HSV color filtering.

Extracts black notation content and removes watermarks.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Tuple, Optional

import config


class WatermarkRemover:
    """Handles watermark removal using HSV color filtering."""

    def __init__(self):
        # HSV thresholds for black/dark content (jianpu notation)
        # H: 0-180, S: 0-255, V: 0-255
        # Keep pixels with low value (dark) and low saturation (grayscale)
        # Use higher V threshold (160) to capture more notation content while removing watermarks
        self.lower_black = np.array([0, 0, 0])
        self.upper_black = np.array([180, 255, 160])  # V threshold - capture up to V=160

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
        # Keep pixels where V < threshold (dark pixels)
        mask = cv2.inRange(hsv, self.lower_black, self.upper_black)

        # mask now has:
        # - white (255) = dark notation pixels to keep
        # - black (0) = light background/watermark pixels to remove

        # Create result: black notation on white background
        # Where mask is white (notation), set to black
        # Where mask is black (background), set to white
        result = np.where(mask[:, :, np.newaxis] == 255, 0, 255).astype(np.uint8)

        # Convert to BGR
        result = cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)

        # Apply morphological operations to repair broken strokes
        gray = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)

        # Gaussian blur to smooth edges before thresholding (reduces jagged edges)
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)

        # Threshold to clean up - use lower threshold (100) to keep more black pixels
        _, binary = cv2.threshold(blurred, 100, 255, cv2.THRESH_BINARY)

        # Erode to thicken black strokes (in white-bg black-text, erode increases black area)
        kernel = np.ones((2, 2), np.uint8)
        thickened = cv2.erode(binary, kernel, iterations=1)

        # Closing to fill small white holes inside black strokes
        final_binary = cv2.morphologyEx(thickened, cv2.MORPH_CLOSE, kernel)

        # Convert back to BGR
        result = cv2.cvtColor(final_binary, cv2.COLOR_GRAY2BGR)

        return result

    def process(self, image_path: str) -> Tuple[np.ndarray, bool]:
        """Process image to remove watermark.

        Args:
            image_path: Path to input image.

        Returns:
            Tuple of (processed_image, had_watermark):
                - processed_image: Image with watermark removed
                - had_watermark: Always True (using new approach)
        """
        # Load image
        img = cv2.imread(str(image_path))
        if img is None:
            raise FileNotFoundError(f"Cannot load image: {image_path}")

        # Remove watermark using HSV filtering
        result = self.remove_watermark(img)

        # Check if there was significant content (not all white)
        gray = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
        non_white_pixels = cv2.countNonZero(gray)
        total_pixels = gray.shape[0] * gray.shape[1]
        had_watermark = non_white_pixels > (total_pixels * 0.01)

        return result, had_watermark

    def save_result(self, img: np.ndarray, output_path: str) -> None:
        """Save processed image.

        Args:
            img: Image to save.
            output_path: Output file path.
        """
        cv2.imwrite(str(output_path), img)


def remove_watermark(image_path: str,
                     output_dir: Optional[Path] = None) -> Tuple[np.ndarray, bool]:
    """Convenience function to remove watermark from image.

    Args:
        image_path: Path to input image.
        output_dir: Optional directory to save result.

    Returns:
        Tuple of (processed_image, had_watermark).
    """
    remover = WatermarkRemover()
    result, had_watermark = remover.process(image_path)

    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        input_name = Path(image_path).stem
        remover.save_result(result, output_dir / f"{input_name}_no_watermark.png")

    return result, had_watermark
