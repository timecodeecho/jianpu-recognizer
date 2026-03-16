"""Geometry detection module with Row-Band constraints."""

import cv2
import numpy as np
from typing import List, Dict, Tuple

class GeometryDetector:
    def detect_staff_rows(self, binary_img: np.ndarray) -> List[Tuple[int, int]]:
        """检测乐谱的水平行带区域"""
        h_sum = np.sum(binary_img, axis=1)
        thresh = np.max(h_sum) * 0.05
        rows = []
        start = -1
        for y, val in enumerate(h_sum):
            if val > thresh and start == -1:
                start = y
            elif val < thresh and start != -1:
                if y - start > 15:
                    rows.append((start, y))
                start = -1
        return rows

    def detect_geometry(self, binary: np.ndarray, ocr_numbers: List[Dict]) -> Dict:
        rows = self.detect_staff_rows(binary)
        results = {"high_note_dots": [], "low_note_dots": [], "duration_lines": [], "bar_lines": []}
        
        # 1. 减时线：在每个数字正下方局部扫描
        for num in ocr_numbers:
            bbox = np.array(num["bbox"]).astype(np.int32)
            xm = int(np.mean(bbox[:, 0]))
            yb = np.max(bbox[:, 1])
            
            roi = binary[yb:yb+30, xm-15:xm+15]
            if roi.size > 0:
                v_proj = np.sum(roi, axis=1)
                for i in range(1, len(v_proj)-1):
                    if v_proj[i] > roi.shape[1] * 0.7 and v_proj[i] > v_proj[i-1]:
                        results["duration_lines"].append({
                            "x1": xm-12, "y1": yb+i, "x2": xm+12, "y2": yb+i
                        })

        # 2. 小节线：仅在行带内检测长竖线
        for rs, re in rows:
            roi = binary[rs:re, :]
            lines = cv2.HoughLinesP(roi, 1, np.pi/180, threshold=20, 
                                   minLineLength=int((re-rs)*0.7), maxLineGap=4)
            if lines is not None:
                for l in lines:
                    x, y1, _, y2 = l[0]
                    # 距离数字中心太近的竖线通常是误报
                    is_num = any(abs(x - np.mean(np.array(n["bbox"])[:,0])) < 15 for n in ocr_numbers)
                    if not is_num:
                        results["bar_lines"].append({"x1": x, "y1": rs+y1, "x2": x, "y2": rs+y2})
        return results

    def create_debug_overlay(self, img, ocr_numbers, geometry):
        vis = img.copy()
        for n in ocr_numbers:
            box = np.array(n["bbox"]).astype(np.int32)
            cv2.polylines(vis, [box], True, (0, 0, 255), 2)
            cv2.putText(vis, n["value"], (box[0][0], box[0][1]-5), 0, 0.6, (0,0,255), 1)
        for l in geometry["duration_lines"]:
            cv2.line(vis, (l["x1"], l["y1"]), (l["x2"], l["y2"]), (0, 255, 0), 2)
        for b in geometry["bar_lines"]:
            cv2.line(vis, (b["x1"], b["y1"]), (b["x2"], b["y2"]), (255, 0, 255), 2)
        return vis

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

        # Draw bar lines (purple)
        for line in geometry.get("bar_lines", []):
            pt1 = (int(line["x1"]), int(line["y1"]))
            pt2 = (int(line["x2"]), int(line["y2"]))
            cv2.line(vis, pt1, pt2, (128, 0, 128), 2)

        return vis