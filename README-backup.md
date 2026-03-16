笛子简谱识别与去水印工具 (Jianpu-Pure-OMR)
1. 项目愿景
开发一个 CLI 工具，将带有复杂水印的简谱图片转化为“干净的二值化图片”以及“可编辑的 MusicXML 文件”。

2. 核心模块与技术路线
A. 图像预处理 (Image Purifier)
输入：带水印的原始图片。

任务：

颜色空间转换：转为 HSV 提取黑色通道，剔除彩色/浅灰色水印。

二值化：使用自适应阈值保留音符细节。

结果输出：保存为 cleaned_score.png。

要求：必须保证最终图片背景纯白，音符墨色深且连贯。

B. 视觉识别 (Vision Parser)
识别对象：

音符：1-7, 0 (休止符)。

时值：减时线（数字下方横线）、延音线（数字右侧 -）、附点（数字右侧 .）。

音高：数字上方/下方的点。

节奏：识别切分音、十六分音符等组合逻辑。

元数据：调号（如 1=G）、拍号（如 2/4）。

技术栈：PaddleOCR (字符定位) + OpenCV (几何形状分析)。

C. 数据导出 (XML Exporter)
目标：生成 output.musicxml。

逻辑：使用 music21 库，根据识别到的 Pitch 和 Duration 构建 Stream，并按小节线划分。

3. 开发环境
Python: 3.10

核心依赖: opencv-python, paddleocr, music21, numpy

4. 实施策略 (对 Claude Code 的指令)
Phase 1: 编写 requirements.txt 并安装依赖。

Phase 2: 实现 purifier.py。这是最关键的一步，需确保 cleaned_score.png 足够干净。

Phase 3: 实现 OCR 定位与几何特征提取逻辑。

Phase 4: 实现 MusicXML 映射与文件保存。