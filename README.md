# JianpuRecognizer

简谱图片识别工具 - 将简谱图片转换为 MusicXML 文件

## 核心理念

**TDD + 增量迭代**：从最简单的开始，逐步增加复杂度

## 功能特性

- **6阶段Pipeline**: 模块化设计，每阶段独立可测试
- **水印去除**: HSV颜色空间过滤，自动提取黑色符号
- **符号识别**:
  - PaddleOCR 识别简谱数字 (1-7) 和休止符 (0)
  - OpenCV 检测高音点、低音点、减时线、小节线
- **MusicXML 生成**: 输出标准的 MusicXML 文件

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
   - pytest (开发依赖)

## 使用方法

### 基本用法

```bash
python main.py input.jpg
```

### 指定输出目录

```bash
python main.py input.jpg --output-dir ./output
```

### 自定义参数

```bash
# 自定义节拍 (默认 4/4)
python main.py input.jpg --beat-count 3 --beat-type 4

# 自定义速度 (默认 90 BPM)
python main.py input.jpg --tempo 120

# 不生成debug图片
python main.py input.jpg --no-debug

# 查看详细输出
python main.py input.jpg --verbose
```

### 命令行参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--output-dir, -o` | 输出目录 | `./output` |
| `--beat-count` | 每小节拍数 | `4` |
| `--beat-type` | 拍号类型 | `4` |
| `--tempo` | 速度BPM | `90` |
| `--verbose` | 显示详细输出 | - |
| `--no-debug` | 不生成debug图片 | - |
| `--gpu` | 使用GPU加速 | - |

## 6阶段Pipeline

```
阶段0：水印去除          → 干净图片
阶段1：基础符号识别      → 数字、圆点、减时线、小节线
阶段2：单音符           → 音符+高音点/低音点+减时线 = 完整音符
阶段3：小节             → 音符+小节线 = 小节
阶段4：整行             → 多个小节 = 一行乐谱
阶段5：完整曲谱         → 多行 = MusicXML
```

### 阶段详情

| 阶段 | 功能 | 输入 | 输出 |
|------|------|------|------|
| 0 | 水印去除 | 原始图片 | 干净图片 |
| 1 | 符号识别 | 干净图片 | 数字、圆点、线条 |
| 2 | 音符组合 | 符号 | 完整音符 |
| 3 | 小节组合 | 音符 | 小节 |
| 4 | 行组合 | 小节 | 行 |
| 5 | MusicXML | 行 | MusicXML文件 |

## 音乐符号识别

| 类别 | 符号 | 识别方式 |
|------|------|---------|
| **音符** | 1-7 | OCR识别 |
| | 高音（上一点） | 圆点在数字上方 |
| | 低音（下一点） | 圆点在数字下方 |
| | 休止符0 | OCR识别0 |
| **时值** | 四分音符 | 无减时线 |
| | 八分音符 | 1条减时线 |
| | 十六分音符 | 2条减时线 |
| | 三十二分音符 | 3条减时线 |
| **小节** | 小节线 | 竖线 |
| | 终止线 | 双竖线 |

## Debug Overlay 输出

每阶段会生成标注图片（可用 `--no-debug` 禁用）：

```
output/
├── {input}_stage0_no_watermark.png  # 去水印结果
├── {input}_stage1_symbols.png       # 符号标注
│   ├── 数字：红色框
│   ├── 高音点：蓝色圆点
│   ├── 低音点：青色圆点
│   ├── 减时线：绿色线
│   └── 小节线：紫红色线
├── {input}_stage2_notes.png         # 音符标注
├── {input}_stage3_bars.png          # 小节分组
├── {input}_stage4_row.png           # 行分隔
└── {input}.musicxml                 # 最终输出
```

## 测试

项目包含单元测试，覆盖所有核心模块。

### 运行测试

```bash
# 运行所有测试
python -m pytest tests/ -v

# 运行特定模块测试
python -m pytest tests/test_stages.py -v

# 显示详细输出
python -m pytest tests/ -v --tb=short
```

### 测试覆盖

| 模块 | 测试内容 |
|------|---------|
| test_config.py | 配置参数验证 |
| test_main.py | 命令行入口和参数解析 |
| test_stages.py | 所有阶段模块 |

## 项目结构

```
jianpu-recognizer/
├── main.py                     # 主入口
├── config.py                   # 配置
├── stages/                     # 阶段模块
│   ├── __init__.py
│   ├── pipeline.py            # Pipeline串联
│   ├── stage0_watermark.py    # 阶段0：水印去除
│   ├── stage1_symbols.py      # 阶段1：符号识别
│   ├── stage2_notes.py        # 阶段2：音符组合
│   ├── stage3_bars.py        # 阶段3：小节组合
│   ├── stage4_row.py         # 阶段4：行组合
│   ├── stage5_musicxml.py    # 阶段5：MusicXML输出
│   ├── ocr_recognizer.py     # OCR识别
│   └── geometry_detector.py  # 几何检测
├── tests/                     # 单元测试
│   ├── test_config.py
│   ├── test_main.py
│   └── test_stages.py
├── input/                     # 输入图片
└── output/                    # 输出目录
```

## 技术栈

- **图像处理**: OpenCV, Pillow
- **OCR 识别**: PaddleOCR
- **MusicXML**: music21
- **Python**: 3.10+

## 简化方向

1. **不识别曲名/作者/节拍/调号** - 默认4/4拍、C调
2. **节拍默认值**: 4/4（用户在MusicXML中手动调整）
3. **调号默认值**: C调
4. **水印处理**: HSV过滤，轻量级方案

## 注意事项

1. 建议使用清晰度较高的简谱图片（建议 300x300 像素以上）
2. 首次运行需要下载 PaddleOCR 模型文件
3. 如需 GPU 加速，需安装 CUDA 版本 的 PaddlePaddle

## 许可证

MIT License
