"""Geometry detection module using OpenCV.

Detects high note dots, low note dots, duration lines, slurs, and bar lines.
"""

import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional

import config


class GeometryDetector:
    """Handles geometric feature detection using OpenCV."""

    def __init__(self):
        pass

    def _get_bbox_coords(self, bbox):
        """Extract x and y coordinates from bbox (handles both list and numpy array formats).

        Args:
            bbox: Bounding box (4 points as [[x,y], ...] or numpy array)

        Returns:
            Tuple of (xs list, ys list)
        """
        if hasattr(bbox, 'flatten'):
            # numpy array format - could be 4x2 or flat 8
            flat = bbox.flatten()
            if len(flat) == 8:
                # Flat format: [x1,y1,x2,y2,x3,y3,x4,y4]
                xs = [flat[0], flat[2], flat[4], flat[6]]
                ys = [flat[1], flat[3], flat[5], flat[7]]
            else:
                # 4x2 format
                xs = [flat[0], flat[2], flat[4], flat[6]]
                ys = [flat[1], flat[3], flat[5], flat[7]]
        else:
            # List format: [[x,y], [x,y], [x,y], [x,y]]
            xs = [p[0] for p in bbox]
            ys = [p[1] for p in bbox]
        return xs, ys

    def _get_bbox_bounds(self, bbox):
        """Get bounding box min/max coordinates.

        Args:
            bbox: Bounding box

        Returns:
            Tuple of (x1, x2, y1, y2)
        """
        xs, ys = self._get_bbox_coords(bbox)
        return min(xs), max(xs), min(ys), max(ys)

    def detect_circles(self, binary_img: np.ndarray,
                       min_radius: int, max_radius: int) -> List[Dict]:
        """Detect circular shapes (note dots).

        Args:
            binary_img: Binary image.
            min_radius: Minimum circle radius.
            max_radius: Maximum circle radius.

        Returns:
            List of detected circles with position and radius.
        """
        # Find contours in binary image
        contours, _ = cv2.findContours(
            binary_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        circles = []
        for contour in contours:
            area = cv2.contourArea(contour)

            # Skip very small or large contours
            if area < 10 or area > 1000:
                continue

            # Fit minimum enclosing circle
            (x, y), radius = cv2.minEnclosingCircle(contour)

            # Check if it looks like a circle
            if radius < min_radius or radius > max_radius:
                continue

            # Check circularity
            perimeter = cv2.arcLength(contour, True)
            if perimeter > 0:
                circularity = 4 * np.pi * area / (perimeter ** 2)

                # Circle should have high circularity (> 0.7)
                if circularity > 0.7:
                    circles.append({
                        "x": float(x),
                        "y": float(y),
                        "radius": float(radius),
                        "area": float(area)
                    })

        return circles

    def detect_high_note_dots(self, binary_img: np.ndarray) -> List[Dict]:
        """Detect high note dots (above the note numbers).

        Args:
            binary_img: Binary image.

        Returns:
            List of detected high note dots.
        """
        circles = self.detect_circles(
            binary_img,
            config.HIGH_NOTE_DOT_MIN_RADIUS,
            config.HIGH_NOTE_DOT_MAX_RADIUS
        )
        return circles

    def detect_low_note_dots(self, binary_img: np.ndarray) -> List[Dict]:
        """Detect low note dots (below the note numbers).

        Args:
            binary_img: Binary image.

        Returns:
            List of detected low note dots.
        """
        circles = self.detect_circles(
            binary_img,
            config.LOW_NOTE_DOT_MIN_RADIUS,
            config.LOW_NOTE_DOT_MAX_RADIUS
        )
        return circles

    def detect_lines(self, binary_img: np.ndarray,
                     min_length: int, max_length: int,
                     thickness: int) -> List[Dict]:
        """Detect lines using Hough Transform.

        Args:
            binary_img: Binary image.
            min_length: Minimum line length.
            max_length: Maximum line length.
            thickness: Expected line thickness.

        Returns:
            List of detected lines.
        """
        # Detect lines
        lines = cv2.HoughLinesP(
            binary_img,
            rho=1,
            theta=np.pi / 180,
            threshold=30,
            minLineLength=min_length,
            maxLineGap=10
        )

        if lines is None:
            return []

        detected_lines = []
        for line in lines:
            x1, y1, x2, y2 = line[0]

            # Calculate line length
            length = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)

            # Skip lines that are too long or too short
            if length < min_length or length > max_length:
                continue

            # Calculate angle
            angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))

            detected_lines.append({
                "x1": float(x1),
                "y1": float(y1),
                "x2": float(x2),
                "y2": float(y2),
                "length": float(length),
                "angle": float(angle)
            })

        return detected_lines

    def detect_duration_lines(self, binary_img: np.ndarray) -> List[Dict]:
        """Detect duration lines (short horizontal lines below notes).

        Duration lines are typically short, horizontal lines.

        Args:
            binary_img: Binary image.

        Returns:
            List of detected duration lines.
        """
        lines = self.detect_lines(
            binary_img,
            config.DURATION_LINE_MIN_LENGTH,
            config.DURATION_LINE_MAX_LENGTH,
            config.DURATION_LINE_THICKNESS
        )

        # Filter for horizontal-ish lines (angle near 0 or 180)
        horizontal_lines = []
        for line in lines:
            angle = abs(line["angle"])
            # Normalize angle to 0-180
            if angle > 90:
                angle = 180 - angle

            # Accept lines within 20 degrees of horizontal
            if angle < 20:
                horizontal_lines.append(line)

        return horizontal_lines

    def detect_slurs(self, binary_img: np.ndarray) -> List[Dict]:
        """Detect slurs/legato lines (curved lines above or below notes).

        Args:
            binary_img: Binary image.

        Returns:
            List of detected slurs.
        """
        # Detect long horizontal-ish lines
        lines = self.detect_lines(
            binary_img,
            config.SLUR_MIN_LENGTH,
            config.SLUR_MAX_LENGTH,
            config.SLUR_THICKNESS
        )

        # Filter for lines that are likely slurs
        slurs = []
        for line in lines:
            angle = abs(line["angle"])
            if angle > 90:
                angle = 180 - angle

            # Slurs are typically horizontal
            if angle < 25:
                slurs.append(line)

        return slurs

    def detect_bar_lines(self, binary_img: np.ndarray) -> List[Dict]:
        """Detect bar lines (vertical lines).

        Args:
            binary_img: Binary image.

        Returns:
            List of detected bar lines.
        """
        lines = self.detect_lines(
            binary_img,
            config.BAR_LINE_MIN_LENGTH,
            binary_img.shape[0],  # Max is image height
            config.BAR_LINE_THICKNESS
        )

        # Filter for vertical lines (angle near 90)
        vertical_lines = []
        for line in lines:
            angle = abs(line["angle"])
            if angle > 90:
                angle = 180 - angle

            # Accept lines within 20 degrees of vertical
            if angle > 70:
                vertical_lines.append(line)

        return vertical_lines

    def get_local_region(self, center_x: float, center_y: float,
                         binary_img: np.ndarray,
                         search_radius: int = 30) -> np.ndarray:
        """Extract local region around a point.

        Args:
            center_x: Center X coordinate.
            center_y: Center Y coordinate.
            binary_img: Binary image.
            search_radius: Search radius in pixels.

        Returns:
            Local binary image region.
        """
        h, w = binary_img.shape[:2]

        # Calculate boundaries
        x1 = max(0, int(center_x) - search_radius)
        x2 = min(w, int(center_x) + search_radius)
        y1 = max(0, int(center_y) - search_radius)
        y2 = min(h, int(center_y) + search_radius)

        return binary_img[y1:y2, x1:x2], x1, y1

    def detect_high_note_dots_near_number(self, binary_img: np.ndarray,
                                          number_bbox) -> Optional[Dict]:
        """Detect high note dots in the region above a number.

        Args:
            binary_img: Binary image.
            number_bbox: Bounding box of the number.

        Returns:
            High note dot dict or None.
        """
        # Get number center using helper
        xs, ys = self._get_bbox_coords(number_bbox)
        center_x = sum(xs) / 4
        center_y = sum(ys) / 4

        # Search above the number (y < center_y)
        # Create a region above the number
        h, w = binary_img.shape[:2]
        search_height = 25
        search_width = 20

        x1 = max(0, int(center_x) - search_width)
        x2 = min(w, int(center_x) + search_width)
        y1 = max(0, int(center_y) - search_height - 10)
        y2 = max(0, int(center_y) - 5)

        if y2 > y1:
            region = binary_img[y1:y2, x1:x2]
            circles = self.detect_circles(region, config.HIGH_NOTE_DOT_MIN_RADIUS, config.HIGH_NOTE_DOT_MAX_RADIUS)

            if circles:
                # Adjust coordinates back to full image (GLOBAL coordinates)
                circle = circles[0]
                return {
                    "x": circle["x"] + x1,
                    "y": circle["y"] + y1,
                    "radius": circle["radius"],
                    "area": circle["area"]
                }

        return None

    def detect_low_note_dots_near_number(self, binary_img: np.ndarray,
                                          number_bbox) -> Optional[Dict]:
        """Detect low note dots in the region below a number.

        Args:
            binary_img: Binary image.
            number_bbox: Bounding box of the number.

        Returns:
            Low note dot dict or None.
        """
        # Get number center using helper
        xs, ys = self._get_bbox_coords(number_bbox)
        center_x = sum(xs) / 4
        center_y = sum(ys) / 4

        # Search below the number (y > center_y)
        h, w = binary_img.shape[:2]
        search_height = 25
        search_width = 20

        x1 = max(0, int(center_x) - search_width)
        x2 = min(w, int(center_x) + search_width)
        y1 = min(h, int(center_y) + 5)
        y2 = min(h, int(center_y) + search_height + 10)

        if y2 > y1:
            region = binary_img[y1:y2, x1:x2]
            circles = self.detect_circles(region, config.LOW_NOTE_DOT_MIN_RADIUS, config.LOW_NOTE_DOT_MAX_RADIUS)

            if circles:
                # Adjust coordinates back to full image
                circle = circles[0]
                return {
                    "x": circle["x"] + x1,
                    "y": circle["y"] + y1,
                    "radius": circle["radius"],
                    "area": circle["area"]
                }

        return None

    def detect_duration_lines_by_projection(self, binary_img: np.ndarray,
                                            number_bbox) -> List[Dict]:
        """Detect duration lines using horizontal projection method.

        Instead of Hough transform, scan the ROI below the number and detect
        horizontal black pixel bands.

        Args:
            binary_img: Binary image (white bg, black text).
            number_bbox: Bounding box of the number.

        Returns:
            List of duration line dicts with GLOBAL coordinates.
        """
        # Get number bounding box using helper
        x1_num, x2_num, y_num_top, y_num_bottom = self._get_bbox_bounds(number_bbox)
        x1_num = int(x1_num)
        x2_num = int(x2_num)
        y_num_bottom = int(y_num_bottom)
        y_num_top = int(y_num_top)
        num_height = y_num_bottom - y_num_top

        h, w = binary_img.shape[:2]

        # Define ROI below the number (in GLOBAL coordinates)
        roi_y1 = y_num_bottom + 2  # Start just below the number
        roi_y2 = min(h, y_num_bottom + num_height + 10)  # Extend by ~1 number height
        roi_x1 = max(0, x1_num - 5)
        roi_x2 = min(w, x2_num + 5)

        if roi_y2 <= roi_y1 or roi_x2 <= roi_x1:
            return []

        roi = binary_img[roi_y1:roi_y2, roi_x1:roi_x2]

        # Horizontal projection: sum black pixels (0) per row
        # In binary image: 0 = black, 255 = white
        row_sums = np.sum(roi == 0, axis=1)  # Count black pixels per row

        # Find rows with significant black content (potential duration lines)
        # A duration line should have many black pixels in a row
        min_black_pixels = max(5, (roi_x2 - roi_x1) * 0.3)  # At least 30% of width

        duration_lines = []
        in_line = False
        line_start_y = 0
        line_pixels = []

        for y_offset in range(len(row_sums)):
            if row_sums[y_offset] > min_black_pixels:
                if not in_line:
                    in_line = True
                    line_start_y = y_offset
                    line_pixels = [y_offset]
                else:
                    line_pixels.append(y_offset)
            else:
                if in_line:
                    # End of a potential line
                    if len(line_pixels) >= 2:  # Line is at least 2 pixels tall
                        # Calculate the center Y of this line
                        line_center_y = sum(line_pixels) / len(line_pixels)

                        # Find the X extent of black pixels at the center
                        center_row = roi[int(line_center_y), :]
                        black_x = np.where(center_row == 0)[0]
                        if len(black_x) > 0:
                            line_x1 = int(black_x[0])
                            line_x2 = int(black_x[-1])
                            line_length = line_x2 - line_x1

                            # Filter: line length should be reasonable (not too short)
                            if line_length >= 3:
                                duration_lines.append({
                                    "x1": line_x1 + roi_x1,
                                    "y1": line_start_y + roi_y1,
                                    "x2": line_x2 + roi_x1,
                                    "y2": line_pixels[-1] + roi_y1,
                                    "length": float(line_length),
                                    "angle": 0.0,  # Horizontal
                                    "y_center": line_center_y + roi_y1
                                })

                    in_line = False
                    line_pixels = []

        # If line extends to end of ROI
        if in_line and len(line_pixels) >= 2:
            line_center_y = sum(line_pixels) / len(line_pixels)
            center_row = roi[int(line_center_y), :]
            black_x = np.where(center_row == 0)[0]
            if len(black_x) > 0 and (black_x[-1] - black_x[0]) >= 3:
                duration_lines.append({
                    "x1": black_x[0] + roi_x1,
                    "y1": line_start_y + roi_y1,
                    "x2": black_x[-1] + roi_x1,
                    "y2": line_pixels[-1] + roi_y1,
                    "length": float(black_x[-1] - black_x[0]),
                    "angle": 0.0,
                    "y_center": line_center_y + roi_y1
                })

        # Sort by Y position
        duration_lines.sort(key=lambda l: l.get("y_center", l["y1"]))

        return duration_lines

    def merge_overlapping_lines(self, lines: List[Dict], y_threshold: int = 3) -> List[Dict]:
        """Merge overlapping horizontal lines using NMS-like approach.

        Args:
            lines: List of line dicts.
            y_threshold: Y coordinate difference threshold for merging.

        Returns:
            List of merged lines.
        """
        if not lines:
            return []

        # Sort by Y coordinate
        sorted_lines = sorted(lines, key=lambda l: (l["y1"] + l["y2"]) / 2)

        merged = []
        current_group = [sorted_lines[0]]

        for i in range(1, len(sorted_lines)):
            prev_line = current_group[-1]
            curr_line = sorted_lines[i]

            # Calculate average Y for both lines
            prev_y = (prev_line["y1"] + prev_line["y2"]) / 2
            curr_y = (curr_line["y1"] + curr_line["y2"]) / 2

            # Check if Y difference is small (within threshold)
            if abs(curr_y - prev_y) < y_threshold:
                # Also check horizontal overlap
                prev_x1, prev_x2 = min(prev_line["x1"], prev_line["x2"]), max(prev_line["x1"], prev_line["x2"])
                curr_x1, curr_x2 = min(curr_line["x1"], curr_line["x2"]), max(curr_line["x1"], curr_line["x2"])

                # If horizontally overlapping or close
                if not (curr_x1 > prev_x2 + 5 or curr_x2 < prev_x1 - 5):
                    current_group.append(curr_line)
                    continue

            # No overlap, finalize current group
            if len(current_group) == 1:
                merged.append(prev_line)
            else:
                # Merge lines in group - take the most horizontal one or average
                best = min(current_group, key=lambda l: abs(l["angle"]) if abs(l["angle"]) < 90 else 180 - abs(l["angle"]))
                merged.append(best)

            current_group = [curr_line]

        # Don't forget the last group
        if len(current_group) == 1:
            merged.append(current_group[0])
        else:
            best = min(current_group, key=lambda l: abs(l["angle"]) if abs(l["angle"]) < 90 else 180 - abs(l["angle"]))
            merged.append(best)

        return merged

    def detect_duration_lines_near_number(self, binary_img: np.ndarray,
                                            number_bbox: np.ndarray) -> List[Dict]:
        """Detect duration lines in the region below a number using projection method.

        Args:
            binary_img: Binary image.
            number_bbox: Bounding box of the number.

        Returns:
            List of duration line dicts.
        """
        # Use projection-based detection instead of Hough transform
        duration_lines = self.detect_duration_lines_by_projection(binary_img, number_bbox)

        return duration_lines

    def detect_bar_lines_near_numbers(self, binary_img: np.ndarray,
                                       numbers: List[Dict]) -> List[Dict]:
        """Detect bar lines using Hough Lines with relaxed constraints.

        Only detect vertical lines within the Y band occupied by the numbers,
        and filter out lines within 20px of image edges.

        Args:
            binary_img: Binary image.
            numbers: List of number dicts from OCR.

        Returns:
            List of bar line dicts.
        """
        if not numbers:
            return []

        bar_lines = []
        h, w = binary_img.shape[:2]

        # Edge filter threshold
        EDGE_MARGIN = 20

        # Get all number bboxes
        number_bboxes = []
        for num in numbers:
            bbox = num.get("bbox")
            if bbox is not None and len(bbox) >= 4:
                # Handle both list and numpy array formats
                if hasattr(bbox, '__iter__') and hasattr(bbox[0], '__iter__'):
                    xs = [int(p[0]) for p in bbox]
                    ys = [int(p[1]) for p in bbox]
                elif hasattr(bbox, 'flatten'):
                    # numpy array
                    flat = bbox.flatten()
                    xs = [int(flat[0]), int(flat[2]), int(flat[4]), int(flat[6])]
                    ys = [int(flat[1]), int(flat[3]), int(flat[5]), int(flat[7])]
                else:
                    continue

                number_bboxes.append({
                    "x1": min(xs),
                    "x2": max(xs),
                    "y1": min(ys),
                    "y2": max(ys),
                    "center_x": sum(xs) / 4,
                    "center_y": sum(ys) / 4,
                })

        if not number_bboxes:
            return []

        # Calculate Y band occupied by numbers
        num_y_min = min(nb["y1"] for nb in number_bboxes)
        num_y_max = max(nb["y2"] for nb in number_bboxes)
        num_y_center = sum(nb["center_y"] for nb in number_bboxes) / len(number_bboxes)

        # Expand Y band slightly for bar line detection
        # Bar lines should be near the Y level of the numbers
        y_band_padding = 50  # Allow bar lines within 50px above/below the numbers
        search_y_min = max(0, int(num_y_min - y_band_padding))
        search_y_max = min(h, int(num_y_max + y_band_padding))

        # Calculate average number height
        heights = [nb["y2"] - nb["y1"] for nb in number_bboxes]
        avg_height = sum(heights) / len(heights)
        min_bar_height = avg_height * 0.5

        # Use HoughLines to detect vertical lines
        lines = cv2.HoughLinesP(
            binary_img,
            rho=1,
            theta=np.pi / 180,
            threshold=15,
            minLineLength=int(min_bar_height),
            maxLineGap=10
        )

        if lines is None:
            return []

        # Get X range of all numbers
        num_x_min = min(nb["x1"] for nb in number_bboxes)
        num_x_max = max(nb["x2"] for nb in number_bboxes)

        for line in lines:
            x1, y1, x2, y2 = line[0]

            # Must be near vertical
            angle = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
            if angle < 70:
                continue

            cx = (x1 + x2) / 2

            # EDGE FILTER: Skip lines within 20px of image edges
            if cx < EDGE_MARGIN or cx > w - EDGE_MARGIN:
                continue

            # Y BAND FILTER: Only accept lines that intersect with the number Y band
            line_y_min = min(y1, y2)
            line_y_max = max(y1, y2)

            # Check if line overlaps with the number Y band
            if line_y_max < search_y_min or line_y_min > search_y_max:
                continue

            # Height check
            line_span = abs(y2 - y1)
            if line_span < min_bar_height:
                continue

            # Margin check: 40px away from any number (stricter)
            too_close = False
            for nb in number_bboxes:
                if nb["x2"] >= cx - 40 and nb["x1"] <= cx + 40:
                    too_close = True
                    break

            if too_close:
                continue

            # Additional: bar line should span significant portion of image height
            # At least 20% of image height (relaxed from 30%)
            if line_span < h * 0.20:
                continue

            # Accept: at edges OR in clear gaps
            at_edge = cx < num_x_min - 30 or cx > num_x_max + 30
            if at_edge:
                bar_lines.append({
                    "x1": int(cx),
                    "y1": int(min(y1, y2)),
                    "x2": int(cx),
                    "y2": int(max(y1, y2)),
                    "length": float(line_span),
                    "angle": float(angle),
                    "is_double": False
                })

        return bar_lines

    def process(self, binary_img: np.ndarray, ocr_numbers: Optional[List[Dict]] = None) -> Dict:
        """Full geometry detection pipeline with optional OCR-guided search.

        Args:
            binary_img: Binary image.
            ocr_numbers: Optional list of OCR number results with bbox for guided search.

        Returns:
            Dictionary containing all detected geometry.
        """
        if ocr_numbers:
            # Guided detection using OCR results
            high_dots = []
            low_dots = []
            duration_lines = []
            bar_lines = []

            for num in ocr_numbers:
                bbox = num.get("bbox")
                if bbox is None:
                    continue

                # Search for high dot above this number
                high_dot = self.detect_high_note_dots_near_number(binary_img, bbox)
                if high_dot:
                    high_dots.append(high_dot)

                # Search for low dot below this number
                low_dot = self.detect_low_note_dots_near_number(binary_img, bbox)
                if low_dot:
                    low_dots.append(low_dot)

                # Search for duration lines below this number
                dur_lines = self.detect_duration_lines_near_number(binary_img, bbox)
                duration_lines.extend(dur_lines)

            # Bar lines based on number positions
            bar_lines = self.detect_bar_lines_near_numbers(binary_img, ocr_numbers)

            # Slurs - still use full image search (harder to localize)
            slurs = self.detect_slurs(binary_img)
        else:
            # Fallback to original full-image detection
            high_dots = self.detect_high_note_dots(binary_img)
            low_dots = self.detect_low_note_dots(binary_img)
            duration_lines = self.detect_duration_lines(binary_img)
            slurs = self.detect_slurs(binary_img)
            bar_lines = self.detect_bar_lines(binary_img)

        return {
            "high_note_dots": high_dots,
            "low_note_dots": low_dots,
            "duration_lines": duration_lines,
            "slurs": slurs,
            "bar_lines": bar_lines
        }

    def create_debug_overlay(self, img: np.ndarray, ocr_numbers: List[Dict],
                            geometry: Dict) -> np.ndarray:
        """Create debug overlay showing numbers, duration lines, and dots.

        Args:
            img: Input image (BGR).
            ocr_numbers: List of OCR number results (should be sorted by X position).
            geometry: Detection results.

        Returns:
            Debug overlay image.
        """
        # Convert to color if grayscale
        if len(img.shape) == 2:
            overlay = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        else:
            overlay = img.copy()

        # Draw number bounding boxes (RED)
        for idx, num in enumerate(ocr_numbers):
            bbox = num.get("bbox", [])
            if len(bbox) >= 4:
                # Handle both list and numpy array formats
                try:
                    pts = np.array(bbox, np.int32)
                except:
                    # Handle flat numpy array
                    if hasattr(bbox, 'flatten'):
                        flat = bbox.flatten()
                        pts = np.array([[flat[0], flat[1]], [flat[2], flat[3]],
                                       [flat[4], flat[5]], [flat[6], flat[7]]], np.int32)
                    else:
                        continue

                cv2.polylines(overlay, [pts], True, (0, 0, 255), 2)

                # Calculate center
                if hasattr(bbox[0], '__iter__') and not isinstance(bbox[0], str):
                    xs = [p[0] for p in bbox]
                    ys = [p[1] for p in bbox]
                else:
                    flat = bbox.flatten() if hasattr(bbox, 'flatten') else bbox
                    xs = [flat[0], flat[2], flat[4], flat[6]]
                    ys = [flat[1], flat[3], flat[5], flat[7]]
                cx = int(sum(xs) / 4)
                cy = int(sum(ys) / 4)

                # Draw number value
                cv2.putText(overlay, num.get("value", "?"), (cx - 5, cy + 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

                # Draw INDEX (small number in top-left of bbox) to debug index matching
                if hasattr(bbox[0], '__iter__') and not isinstance(bbox[0], str):
                    x1 = min(p[0] for p in bbox)
                    y1 = min(p[1] for p in bbox)
                else:
                    flat = bbox.flatten() if hasattr(bbox, 'flatten') else bbox
                    x1 = min(flat[0], flat[2], flat[4], flat[6])
                    y1 = min(flat[1], flat[3], flat[5], flat[7])
                cv2.putText(overlay, f"[{idx}]", (x1, y1 - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 0), 1)

        # Draw duration lines (GREEN)
        for line in geometry.get("duration_lines", []):
            pt1 = (int(line["x1"]), int(line["y1"]))
            pt2 = (int(line["x2"]), int(line["y2"]))
            cv2.line(overlay, pt1, pt2, (0, 255, 0), 2)

        # Draw high note dots (BLUE)
        for dot in geometry.get("high_note_dots", []):
            center = (int(dot["x"]), int(dot["y"]))
            radius = int(dot["radius"])
            cv2.circle(overlay, center, radius, (255, 0, 0), 2)

        # Draw low note dots (CYAN)
        for dot in geometry.get("low_note_dots", []):
            center = (int(dot["x"]), int(dot["y"]))
            radius = int(dot["radius"])
            cv2.circle(overlay, center, radius, (255, 255, 0), 2)

        # Draw bar lines (MAGENTA)
        for line in geometry.get("bar_lines", []):
            pt1 = (int(line["x1"]), int(line["y1"]))
            pt2 = (int(line["x2"]), int(line["y2"]))
            cv2.line(overlay, pt1, pt2, (255, 0, 255), 2)

        return overlay

    def visualize_detection(self, img: np.ndarray, geometry: Dict) -> np.ndarray:
        """Visualize detected geometry on image.

        Args:
            img: Input image.
            geometry: Detection results.

        Returns:
            Image with visualized geometry.
        """
        # Make a copy
        vis = img.copy()

        # Convert to color if grayscale
        if len(vis.shape) == 2:
            vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)

        # Draw high note dots (red)
        for dot in geometry.get("high_note_dots", []):
            center = (int(dot["x"]), int(dot["y"]))
            radius = int(dot["radius"])
            cv2.circle(vis, center, radius, (0, 0, 255), 2)

        # Draw low note dots (blue)
        for dot in geometry.get("low_note_dots", []):
            center = (int(dot["x"]), int(dot["y"]))
            radius = int(dot["radius"])
            cv2.circle(vis, center, radius, (255, 0, 0), 2)

        # Draw duration lines (green)
        for line in geometry.get("duration_lines", []):
            pt1 = (int(line["x1"]), int(line["y1"]))
            pt2 = (int(line["x2"]), int(line["y2"]))
            cv2.line(vis, pt1, pt2, (0, 255, 0), 2)

        # Draw slurs (orange)
        for line in geometry.get("slurs", []):
            pt1 = (int(line["x1"]), int(line["y1"]))
            pt2 = (int(line["x2"]), int(line["y2"]))
            cv2.line(vis, pt1, pt2, (0, 165, 255), 2)

        # Draw bar lines (purple)
        for line in geometry.get("bar_lines", []):
            pt1 = (int(line["x1"]), int(line["y1"]))
            pt2 = (int(line["x2"]), int(line["y2"]))
            cv2.line(vis, pt1, pt2, (128, 0, 128), 2)

        return vis


def detect_geometry(binary_img: np.ndarray, ocr_numbers: Optional[List[Dict]] = None) -> Dict:
    """Convenience function to detect geometry from binary image.

    Args:
        binary_img: Binary image.
        ocr_numbers: Optional list of OCR number results with bbox for guided search.

    Returns:
        Dictionary containing detection results.
    """
    detector = GeometryDetector()
    return detector.process(binary_img, ocr_numbers)
