# JianpuRecognizer

简谱图片识别工具 - 将简谱图片转换为 MusicXML 文件

## 功能特性

- **图像预处理**: 灰度化、降噪、倾斜校正、二值化
- **水印去除**: HSV颜色空间过滤，自动提取黑色符号并去除水印
- **符号识别**:
  - PaddleOCR 识别简谱数字 (1-7) 和休止符 (0)
  - 识别节拍 (如 4/4, 2/4) 和调号 (如 1=C)
  - OpenCV 检测高音点、低音点、减时线、小节线
- **MusicXML 生成**: 输出标准的 MusicXML 文件，可导入 MuseScore、Finale 等音乐软件

## 环境要求

- Python 3.10+
- macOS / Linux / Windows

## 安装

1. 克隆或下载本项目

2. 创建虚拟环境（推荐）:
   ```bash
   python -m venv venv
   source venv/bin/activate  # macOS/Linux
   # 或
   venv\Scripts\activate  # Windows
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
   - pytest (开发依赖，用于单元测试)

## 使用方法

### 基本用法

```bash
python main.py input.jpg
```

### 指定输出目录

```bash
python main.py input.jpg --output-dir ./output
```

### 查看详细输出

```bash
python main.py input.jpg --verbose
```

### 完整示例

```bash
# 进入项目目录
cd jianpu-recognizer

# 激活虚拟环境
source venv/bin/activate

# 运行识别
python main.py input/anbianke.jpg --verbose
```

## 输出文件

运行后会在输出目录生成以下文件：

| 文件 | 说明 |
|------|------|
| `{input}_no_watermark.png` | 去水印后的图片 |
| `{input}.musicxml` | 可导入音乐软件的乐谱文件 |

## 配置

编辑 `config.py` 可调整以下参数：

- 图像处理参数（降噪核大小、阈值等）
- OCR 参数（语言、置信度阈值）
- 几何检测参数（圆点半径、线条长度等）
- MusicXML 参数（默认节拍、速度等）

## 测试

项目包含 133 个单元测试，覆盖所有核心模块。

### 运行测试

```bash
# 安装测试依赖
pip install pytest

# 运行所有测试
python -m pytest tests/ -v

# 运行特定模块测试
python -m pytest tests/test_config.py -v

# 显示详细输出
python -m pytest tests/ -v --tb=short
```

### 测试覆盖

| 模块 | 测试数量 | 测试内容 |
|------|---------|---------|
| config.py | 11 | 配置参数验证 |
| preprocessor.py | 15 | 图像预处理（灰度化、降噪、倾斜校正、二值化）|
| watermark.py | 9 | 水印去除（HSV颜色过滤）|
| ocr_recognizer.py | 15 | OCR识别（数字、节拍、调号提取）|
| geometry_detector.py | 27 | 几何检测（圆点、线条、小节线）|
| symbol_parser.py | 22 | 符号解析（时值计算、节奏型识别）|
| musicxml.py | 19 | MusicXML生成 |
| main.py | 15 | 命令行入口和参数验证 |

## 项目结构

```
jianpu-recognizer/
├── main.py                 # 命令行入口
├── config.py               # 配置文件
├── requirements.txt        # Python 依赖
├── tests/                  # 单元测试
│   ├── test_config.py
│   ├── test_preprocessor.py
│   ├── test_watermark.py
│   ├── test_ocr_recognizer.py
│   ├── test_geometry_detector.py
│   ├── test_symbol_parser.py
│   ├── test_musicxml.py
│   └── test_main.py
├── modules/
│   ├── preprocessor.py     # 图像预处理
│   ├── watermark.py        # 水印检测/去除
│   ├── ocr_recognizer.py  # PaddleOCR 识别
│   ├── geometry_detector.py # OpenCV 几何特征检测
│   ├── symbol_parser.py   # 符号解析
│   └── musicxml.py        # MusicXML 生成
├── input/                  # 输入图片目录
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
