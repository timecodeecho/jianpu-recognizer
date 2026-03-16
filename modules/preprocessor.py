"""Image preprocessing module.

Handles grayscale conversion, denoising, tilt correction using Hough Transform,
and binarization.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Optional, Tuple

import config


class ImagePreprocessor:
    """Handles image preprocessing operations."""

    def __init__(self):
        self.denoise_kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (config.DENOISE_KERNEL_SIZE, config.DENOISE_KERNEL_SIZE)
        )

    def load_image(self, image_path: str) -> np.ndarray:
        """Load an image from file.

        Args:
            image_path: Path to the image file.

        Returns:
            Loaded image as numpy array.

        Raises:
            FileNotFoundError: If image cannot be loaded.
        """
        img = cv2.imread(str(image_path))
        if img is None:
            raise FileNotFoundError(f"Cannot load image: {image_path}")
        return img

    def to_grayscale(self, img: np.ndarray) -> np.ndarray:
        """Convert image to grayscale.

        Args:
            img: Input color image.

        Returns:
            Grayscale image.
        """
        if len(img.shape) == 2:
            return img

        # Use luminance method: 0.299*R + 0.587*G + 0.114*B
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return gray

    def denoise(self, gray_img: np.ndarray) -> np.ndarray:
        """Apply denoising to grayscale image.

        Args:
            gray_img: Grayscale image.

        Returns:
            Denoised grayscale image.
        """
        # Apply median blur for salt-and-pepper noise
        denoised = cv2.medianBlur(gray_img, config.DENOISE_KERNEL_SIZE)

        # Optional: Apply morphological opening to remove small noise
        # denoised = cv2.morphologyEx(denoised, cv2.MORPH_OPEN, self.denoise_kernel)

        return denoised

    def detect_tilt_angle(self, gray_img: np.ndarray) -> float:
        """Detect tilt angle using Hough Transform.

        Args:
            gray_img: Grayscale image.

        Returns:
            Tilt angle in degrees (0 if no significant tilt detected).
        """
        # Apply edge detection
        edges = cv2.Canny(gray_img, 50, 150, apertureSize=3)

        # Detect lines using Hough Transform (probabilistic version)
        lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi / 180,
            threshold=config.HOUGH_THRESHOLD,
            minLineLength=config.HOUGH_MIN_LINE_LENGTH,
            maxLineGap=config.HOUGH_MAX_LINE_GAP
        )

        if lines is None or len(lines) == 0:
            return 0.0

        # Calculate average angle of horizontal-ish lines
        angles = []
        for line in lines[:20]:  # Consider first 20 lines
            x1, y1, x2, y2 = line[0]
            # Calculate angle
            angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))

            # Only consider near-horizontal lines
            if abs(angle) < config.HOUGH_ANGLE_TOLERANCE:
                angles.append(angle)

        if not angles:
            return 0.0

        # Return median angle
        median_angle = np.median(angles)
        return median_angle

    def correct_tilt(self, gray_img: np.ndarray, angle: float) -> np.ndarray:
        """Correct image tilt.

        Args:
            gray_img: Grayscale image.
            angle: Tilt angle in degrees.

        Returns:
            Tilt-corrected image.
        """
        if abs(angle) < 0.1:
            return gray_img

        # Get image center
        h, w = gray_img.shape[:2]
        center = (w // 2, h // 2)

        # Create rotation matrix
        M = cv2.getRotationMatrix2D(center, angle, 1.0)

        # Rotate image
        rotated = cv2.warpAffine(
            gray_img, M, (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=255
        )

        return rotated

    def binarize(self, gray_img: np.ndarray) -> np.ndarray:
        """Apply binarization to grayscale image.

        Args:
            gray_img: Grayscale image.

        Returns:
            Binary image (white background, black foreground).
        """
        if config.OTSU_THRESHOLD:
            # Use Otsu's thresholding
            _, binary = cv2.threshold(
                gray_img, 0, 255,
                cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )
        else:
            # Use adaptive thresholding
            binary = cv2.adaptiveThreshold(
                gray_img, 255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                config.ADAPTIVE_BLOCK_SIZE,
                config.ADAPTIVE_C_CONSTANT
            )

        return binary

    def preprocess(self, image_path: str,
                   correct_tilt: bool = True) -> Tuple[np.ndarray, np.ndarray, float]:
        """Apply full preprocessing pipeline.

        Args:
            image_path: Path to input image.
            correct_tilt: Whether to apply tilt correction.

        Returns:
            Tuple of (original_gray, preprocessed_binary, tilt_angle).
        """
        # Load image
        original = self.load_image(image_path)

        # Convert to grayscale
        gray = self.to_grayscale(original)

        # Denoise
        denoised = self.denoise(gray)

        # Detect and correct tilt
        tilt_angle = 0.0
        if correct_tilt:
            tilt_angle = self.detect_tilt_angle(denoised)
            denoised = self.correct_tilt(denoised, tilt_angle)

        # Binarize
        binary = self.binarize(denoised)

        return gray, binary, tilt_angle

    def save_image(self, img: np.ndarray, output_path: str) -> None:
        """Save image to file.

        Args:
            img: Image to save.
            output_path: Output file path.
        """
        cv2.imwrite(str(output_path), img)


def preprocess_image(image_path: str, output_dir: Optional[Path] = None) -> dict:
    """Convenience function to preprocess an image.

    Args:
        image_path: Path to input image.
        output_dir: Optional directory to save intermediate results.

    Returns:
        Dictionary containing preprocessing results.
    """
    preprocessor = ImagePreprocessor()

    # Preprocess
    gray, binary, tilt_angle = preprocessor.preprocess(image_path)

    result = {
        "gray": gray,
        "binary": binary,
        "tilt_angle": tilt_angle
    }

    # Save intermediate if requested
    if output_dir and config.SAVE_INTERMEDIATE:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        input_name = Path(image_path).stem
        preprocessor.save_image(gray, output_dir / f"{input_name}_gray.png")
        preprocessor.save_image(binary, output_dir / f"{input_name}_binary.png")

    return result
