"""OCR recognition module using PaddleOCR.

Recognizes numbers (1-7), time signature, key signature, and other text.
"""

import re
from typing import List, Dict, Optional, Tuple
from pathlib import Path

import cv2
import numpy as np
from paddleocr import PaddleOCR

import config


class OCRRecognizer:
    """Handles OCR recognition using PaddleOCR."""

    def __init__(self, use_gpu: bool = False):
        """Initialize PaddleOCR.

        Args:
            use_gpu: Whether to use GPU acceleration.
        """
        # Use default parameters for PaddleOCR
        self.ocr = PaddleOCR()

    def recognize(self, img: np.ndarray) -> List[Dict]:
        """Recognize text in image.

        Args:
            img: Input image (numpy array).

        Returns:
            List of recognition results, each containing:
                - text: recognized text
                - bbox: bounding box coordinates
                - confidence: confidence score
        """
        results = self.ocr.ocr(img)

        if results is None or len(results) == 0:
            return []

        # Parse results - handle PaddleOCR v5 output format
        parsed_results = []

        # New PaddleOCR v5 format returns OCRResult object with dt_polys, rec_texts, rec_scores
        for result in results:
            if hasattr(result, 'rec_texts') and hasattr(result, 'dt_polys'):
                # New format: OCRResult object
                rec_texts = result.rec_texts or []
                dt_polys = result.dt_polys or []
                rec_scores = result.rec_scores or []

                for i, text in enumerate(rec_texts):
                    bbox = dt_polys[i] if i < len(dt_polys) else []
                    confidence = rec_scores[i] if i < len(rec_scores) else 0.0

                    parsed_results.append({
                        "text": text,
                        "bbox": bbox,
                        "confidence": confidence
                    })
            elif isinstance(result, list):
                # Old format: list of lists
                for item in result:
                    if item is None:
                        continue
                    if isinstance(item, list) and len(item) >= 2:
                        bbox = item[0]
                        info = item[1]
                        if isinstance(info, tuple):
                            text = info[0]
                            confidence = info[1] if len(info) > 1 else 0.0
                        elif isinstance(info, list):
                            text = info[0]
                            confidence = info[1] if len(info) > 1 else 0.0
                        else:
                            text = str(info)
                            confidence = 0.0
                        parsed_results.append({
                            "text": text,
                            "bbox": bbox,
                            "confidence": confidence
                        })
            elif isinstance(result, dict):
                # Dict format
                rec_texts = result.get('rec_texts', [])
                dt_polys = result.get('dt_polys', [])
                rec_scores = result.get('rec_scores', [])

                for i, text in enumerate(rec_texts):
                    bbox = dt_polys[i] if i < len(dt_polys) else []
                    confidence = rec_scores[i] if i < len(rec_scores) else 0.0
                    parsed_results.append({
                        "text": text,
                        "bbox": bbox,
                        "confidence": confidence
                    })

        return parsed_results

    def extract_numbers(self, results: List[Dict]) -> List[Dict]:
        """Extract number results (1-7, 0 for rest).

        Args:
            results: List of OCR results.

        Returns:
            List of number results with their positions.
        """
        numbers = []
        for result in results:
            text = result["text"].strip()

            # Match single digit numbers
            if text in config.OCR_NUMBER_CLASSES:
                numbers.append({
                    "value": text,
                    "bbox": result["bbox"],
                    "confidence": result["confidence"],
                    "type": "note" if text != "0" else "rest"
                })

        return numbers

    def extract_time_signature(self, results: List[Dict]) -> Optional[Dict]:
        """Extract time signature (e.g., 4/4, 2/4, 3/4).

        Args:
            results: List of OCR results.

        Returns:
            Time signature dict with beat_count and beat_type, or None.
        """
        # Common time signatures in jianpu
        time_pattern = re.compile(r'^(\d+)/(\d+)$')

        for result in results:
            text = result["text"].strip()

            match = time_pattern.match(text)
            if match:
                beat_count = int(match.group(1))
                beat_type = int(match.group(2))

                # Validate reasonable values
                if beat_count in [2, 3, 4, 6, 9, 12] and beat_type in [2, 4, 8, 16]:
                    return {
                        "beat_count": beat_count,
                        "beat_type": beat_type,
                        "bbox": result["bbox"],
                        "confidence": result["confidence"]
                    }

        return None

    def extract_key_signature(self, results: List[Dict]) -> Optional[Dict]:
        """Extract key signature (e.g., 1=C, 1=G, 2=D).

        Args:
            results: List of OCR results.

        Returns:
            Key signature dict, or None.
        """
        # Key signature pattern: number=letter (e.g., 1=C)
        key_pattern = re.compile(r'^(\d+)=([A-Ga-g])$')

        for result in results:
            text = result["text"].strip()

            match = key_pattern.match(text)
            if match:
                note_num = match.group(1)
                key_letter = match.group(2).upper()

                return {
                    "note_number": note_num,
                    "key": key_letter,
                    "bbox": result["bbox"],
                    "confidence": result["confidence"]
                }

        return None

    def extract_title(self, results: List[Dict], top_region_threshold: float = 0.3) -> Optional[str]:
        """Extract title from top region of image.

        Args:
            results: List of OCR results.
            top_region_threshold: Threshold for top region (0-1).

        Returns:
            Title string if found.
        """
        if not results:
            return None

        # Find results in top region of image
        # Assuming results are sorted by vertical position
        height = results[0]["bbox"][0][1]  # Use first bbox to estimate height

        top_results = [
            r for r in results
            if r["bbox"][0][1] < height * top_region_threshold
        ]

        if not top_results:
            return None

        # Combine text from top region
        title_parts = [r["text"] for r in top_results]
        title = "".join(title_parts)

        return title if title else None

    def get_all_text(self, results: List[Dict]) -> str:
        """Get all recognized text concatenated.

        Args:
            results: List of OCR results.

        Returns:
            All recognized text.
        """
        return " ".join([r["text"] for r in results])

    def get_position(self, bbox) -> Tuple[float, float]:
        """Get center position from bounding box.

        Args:
            bbox: Bounding box coordinates.

        Returns:
            Tuple of (x, y) center coordinates.
        """
        points = bbox
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        return (sum(xs) / 4, sum(ys) / 4)


def recalibrate_bboxes(img: np.ndarray, numbers: List[Dict]) -> List[Dict]:
    """Recalibrate number bounding boxes using actual pixel content.

    Uses cv2.boundingRect on the actual black pixels to get tighter boxes
    that don't include duration lines below or dots above.

    Args:
        img: Binary image (white bg, black text).
        numbers: List of number dicts with bboxes.

    Returns:
        Updated list of number dicts with recalculated bboxes.
    """
    import cv2

    # Ensure image is grayscale
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img

    # Binarize if needed
    _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)

    for num in numbers:
        bbox = num.get("bbox")
        if bbox is None or len(bbox) < 4:
            continue

        # Get current bbox bounds
        xs = [p[0] for p in bbox]
        ys = [p[1] for p in bbox]
        x1, x2 = int(min(xs)), int(max(xs))
        y1, y2 = int(min(ys)), int(max(ys))

        # Add small margin
        margin = 2
        x1 = max(0, x1 - margin)
        x2 = min(gray.shape[1], x2 + margin)
        y1 = max(0, y1 - margin)
        y2 = min(gray.shape[0], y2 + margin)

        # Extract region
        roi = binary[y1:y2, x1:x2]

        # Find contours of actual black pixels
        contours, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if contours:
            # Get the largest contour (the number itself)
            largest_contour = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(largest_contour)

            # Only recalculate if contour is significant
            if area > 10:
                # Get bounding rect of the contour
                cx, cy, cw, ch = cv2.boundingRect(largest_contour)

                # Convert back to image coordinates
                new_x1 = x1 + cx
                new_y1 = y1 + cy
                new_x2 = new_x1 + cw
                new_y2 = new_y1 + ch

                # Create new bbox as 4-point polygon
                num["bbox"] = [
                    [new_x1, new_y1],
                    [new_x2, new_y1],
                    [new_x2, new_y2],
                    [new_x1, new_y2]
                ]

    return numbers


def recognize_from_image(img: np.ndarray, use_gpu: bool = False) -> Dict:
    """Convenience function to recognize text from image.

    Args:
        img: Input image (numpy array).
        use_gpu: Whether to use GPU.

    Returns:
        Dictionary containing all recognition results.
    """
    recognizer = OCRRecognizer(use_gpu=use_gpu)

    # Run OCR
    results = recognizer.recognize(img)

    # Extract specific elements
    numbers = recognizer.extract_numbers(results)
    time_sig = recognizer.extract_time_signature(results)
    key_sig = recognizer.extract_key_signature(results)
    title = recognizer.extract_title(results)
    all_text = recognizer.get_all_text(results)

    return {
        "all_results": results,
        "numbers": numbers,
        "time_signature": time_sig,
        "key_signature": key_sig,
        "title": title,
        "all_text": all_text
    }


def recognize_from_file(image_path: str, use_gpu: bool = False) -> Dict:
    """Convenience function to recognize text from image file.

    Args:
        image_path: Path to image file.
        use_gpu: Whether to use GPU.

    Returns:
        Dictionary containing all recognition results.
    """
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Cannot load image: {image_path}")

    return recognize_from_image(img, use_gpu=use_gpu)
