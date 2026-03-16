import re
import cv2
import numpy as np
from paddleocr import PaddleOCR

import config


class OCRRecognizer:
    def __init__(self, use_gpu: bool = False):
        # 兼容性最好的初始化
        self.ocr = PaddleOCR(use_angle_cls=True, lang="ch")

    def recognize(self, img: np.ndarray):
        results = self.ocr.ocr(img)
        if not results or not results[0]: return []

        parsed = []
        for line in results[0]:
            # 兼容新版对象格式和旧版列表格式
            if isinstance(line, (list, tuple)) and len(line) == 2:
                parsed.append({"bbox": line[0], "text": line[1][0], "conf": line[1][1]})
            elif hasattr(line, 'rec_texts'): # 适配 PaddleX 模式
                for i in range(len(line.rec_texts)):
                    parsed.append({"bbox": line.dt_polys[i], "text": line.rec_texts[i], "conf": line.rec_scores[i]})
        return parsed

    def extract_numbers(self, results):
        numbers = []
        for res in results:
            text = str(res.get("text", "")).strip()
            # 提取 0-7 及其位置
            match = re.search(r'[0-7]', text)
            if match:
                numbers.append({"value": match.group(), "bbox": res["bbox"], "confidence": res.get("conf", 0)})
        return numbers

    def extract_time_signature(self, results):
        """提取拍号 (如 4/4, 2/4, 3/4)"""
        time_pattern = re.compile(r'^(\d+)/(\d+)$')
        for res in results:
            text = str(res.get("text", "")).strip()
            match = time_pattern.match(text)
            if match:
                beat_count = int(match.group(1))
                beat_type = int(match.group(2))
                if beat_count in [2, 3, 4, 6, 9, 12] and beat_type in [2, 4, 8, 16]:
                    return {
                        "beat_count": beat_count,
                        "beat_type": beat_type,
                        "bbox": res["bbox"],
                        "confidence": res.get("conf", 0)
                    }
        return None


    def extract_key_signature(self, results):
        """提取调号 (如 1=C, 1=G)"""
        key_pattern = re.compile(r'^(\d+)=([A-Ga-g])$')
        for res in results:
            text = str(res.get("text", "")).strip()
            match = key_pattern.match(text)
            if match:
                return {
                    "note_number": match.group(1),
                    "key": match.group(2).upper(),
                    "bbox": res["bbox"],
                    "confidence": res.get("conf", 0)
                }
        return None


def recalibrate_bboxes(img: np.ndarray, numbers: list) -> list:
    """使用实际像素内容重新校准数字边界框

    Args:
        img: 二值图像 (白底黑字)
        numbers: 包含边界框的数字列表

    Returns:
        更新后的数字列表
    """
    # 确保图像是灰度图
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img

    # 二值化
    _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)

    for num in numbers:
        bbox = num.get("bbox")
        if bbox is None or len(bbox) < 4:
            continue

        # 获取当前边界框范围
        xs = [p[0] for p in bbox]
        ys = [p[1] for p in bbox]
        x1, x2 = int(min(xs)), int(max(xs))
        y1, y2 = int(min(ys)), int(max(ys))

        # 添加小边距
        margin = 2
        x1 = max(0, x1 - margin)
        x2 = min(gray.shape[1], x2 + margin)
        y1 = max(0, y1 - margin)
        y2 = min(gray.shape[0], y2 + margin)

        # 提取区域
        roi = binary[y1:y2, x1:x2]

        # 查找实际黑色像素的轮廓
        contours, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if contours:
            # 获取最大轮廓 (数字本身)
            largest_contour = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(largest_contour)

            # 只在轮廓足够大时重新计算
            if area > 10:
                # 获取轮廓的边界矩形
                cx, cy, cw, ch = cv2.boundingRect(largest_contour)

                # 转换回图像坐标
                new_x1 = x1 + cx
                new_y1 = y1 + cy
                new_x2 = new_x1 + cw
                new_y2 = new_y1 + ch

                # 创建新的4点边界框
                num["bbox"] = [
                    [new_x1, new_y1],
                    [new_x2, new_y1],
                    [new_x2, new_y2],
                    [new_x1, new_y2]
                ]

    return numbers


def recognize_from_image(img: np.ndarray, use_gpu: bool = False):
    """供 main.py 直接调用的辅助函数"""
    rec = OCRRecognizer(use_gpu=use_gpu)
    res = rec.recognize(img)
    return {
        "numbers": rec.extract_numbers(res),
        "time_signature": rec.extract_time_signature(res),
        "key_signature": rec.extract_key_signature(res),
        "all_text": [r["text"] for r in res]
    }