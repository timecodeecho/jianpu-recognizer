# JianpuRecognizer

简谱图片识别工具 - 将简谱图片转换为 MusicXML 文件

## 功能特性

- **图像预处理**: 灰度化、降噪、倾斜校正、二值化
- **水印去除**: HSV颜色空间过滤(V<160) + 形态学操作修复笔画
- **符号识别**:
  - PaddleOCR 识别简谱数字 (1-7) 和休止符 (0)
  - 识别节拍 (如 4/4, 2/4) 和调号 (如 1=C)
  - **BBox二次校准**: 使用 cv2.boundingRect 精准包裹数字
  - **OCR引导的局部搜索**: 以数字坐标为中心检测几何符号
  - **投影法检测减时线**: 水平像素扫描检测短横线
  - **Hough检测小节线**: 竖线检测 + 边缘约束
- **MusicXML 生成**: 输出标准的 MusicXML 文件，可导入 MuseScore、Finale 等音乐软件
- **Debug可视化**: 生成 overlay 图片显示检测结果

## 环境要求

- Python 3.10+
- macOS / Linux / Windows

## 安装

1. 克隆或下载本项目

2. 创建虚拟环境（推荐）:
   ```bash
   python -m venv venv-jpr
   source venv-jpr/bin/activate  # macOS/Linux
   # 或
   venv-jpr\Scripts\activate  # Windows
   ```

3. 安装依赖:
   ```bash
   pip install -r requirements.txt
   ```

   依赖包括:
   - opencv-python
   - numpy
   - Pillow
   - paddlepaddle
   - paddleocr
   - music21

## 使用方法

### 基本用法

```bash
python main.py input.jpg
```

### 指定输出目录

```bash
python main.py input.jpg --output-dir ./output
```

### 查看详细输出（含检测报告）

```bash
python main.py input.jpg --verbose
```

### 可视化检测结果

```bash
python main.py input.jpg --verbose --visualize
```

### 完整示例

```bash
# 进入项目目录
cd jianpu-recognizer

# 激活虚拟环境
source venv-jpr/bin/activate

# 运行识别
python main.py input/canghai.jpg --verbose
```

## 输出文件

运行后会在输出目录生成以下文件：

| 文件 | 说明 |
|------|------|
| `{input}_no_watermark.png` | 去水印后的图片 |
| `{input}_debug_overlay.png` | 可视化检测结果(红框=数字，绿线=减时线，蓝点=高音点，紫线=小节线) |
| `{input}.musicxml` | 可导入音乐软件的乐谱文件 |
| `{input}_visualized.png` | (--visualize) 几何检测可视化 |

## 技术原理

### 水印去除

1. HSV颜色空间过滤：提取 V<160 的深色像素
2. GaussianBlur(3x3) 平滑边缘
3. threshold(100) 二值化
4. erode(2x2) + MORPH_CLOSE(2x2) 让变细的笔画"长胖"

### OCR引导的几何检测

以OCR识别的数字坐标为中心进行局部搜索，避免全图Hough变换的误报：

- **高音点**: 数字上方 15x15 ROI 内检测圆形
- **低音点**: 数字下方 15x15 ROI 内检测圆形
- **减时线**: 投影法 - ROI内水平像素扫描检测黑色条带
- **小节线**: HoughLinesP + 高度约束(>20%图高) + 距数字>40px

### BBox二次校准

使用 cv2.boundingRect 对 OCR 返回的 bbox 进行像素级校准，确保红框紧紧包裹数字。

## 配置

编辑 `config.py` 可调整以下参数：

- 图像处理参数（降噪核大小、阈值等）
- OCR 参数（语言、置信度阈值）
- 几何检测参数（圆点半径、线条长度等）
- MusicXML 参数（默认节拍、速度等）

## 项目结构

```
jianpu-recognizer/
├── main.py                 # 命令行入口
├── config.py               # 配置文件
├── requirements.txt        # Python 依赖
├── README.md               # 使用说明
├── design.md               # 架构设计文档
├── modules/
│   ├── __init__.py
│   ├── preprocessor.py     # 图像预处理
│   ├── watermark.py        # 水印检测/去除
│   ├── ocr_recognizer.py  # PaddleOCR 识别 + BBox校准
│   ├── geometry_detector.py # OCR引导的几何检测
│   ├── symbol_parser.py   # 符号解析
│   └── musicxml.py        # MusicXML 生成
├── input/                  # 输入图片目录
│   ├── anbianke.jpg
│   └── canghai.jpg
└── output/                 # 输出目录
```

## 技术栈

- **图像处理**: OpenCV, Pillow
- **OCR 识别**: PaddleOCR
- **MusicXML**: music21
- **Python**: 3.10+

## 注意事项

1. 建议使用清晰度较高的简谱图片（建议 300x300 像素以上）
2. 首次运行需要下载 PaddleOCR 模型文件
3. 如需 GPU 加速，需安装 CUDA 版本 的 PaddlePaddle

## 许可证

MIT License
