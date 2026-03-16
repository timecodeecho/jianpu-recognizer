"""Configuration settings for JianpuRecognizer."""

import os
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent
OUTPUT_DIR = PROJECT_ROOT / "output"

# Image processing settings
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}
MIN_IMAGE_SIZE = (300, 300)

# Preprocessing settings
GRAYSCALE_METHOD = "luminance"  # luminance, average, or opencv
DENOISE_KERNEL_SIZE = 3
OTSU_THRESHOLD = True
ADAPTIVE_BLOCK_SIZE = 11
ADAPTIVE_C_CONSTANT = 2

# Tilt correction settings
HOUGH_THRESHOLD = 100
HOUGH_MIN_LINE_LENGTH = 50
HOUGH_MAX_LINE_GAP = 10
HOUGH_ANGLE_TOLERANCE = 0.5  # degrees

# Watermark removal settings
HSV_BLACK_LOWER = (0, 0, 0)
HSV_BLACK_UPPER = (180, 255, 80)
INPAINT_RADIUS = 3
INPAINT_METHOD = "telea"  # telea or navier-stokes

# OCR settings
OCR_USE_ANGLE_CLS = True
OCR_DET_DB_THRESHOLD = 0.3
OCR_DET_DB_BOX_THRESHOLD = 0.6
OCR_REC_BEAM_SCORE_THRESHOLD = 0.5
OCR_LANGUAGE = "ch"  # Chinese
# Supported digits in jianpu
OCR_NUMBER_CLASSES = ["1", "2", "3", "4", "5", "6", "7", "0"]

# Geometry detection settings
HIGH_NOTE_DOT_MIN_RADIUS = 3
HIGH_NOTE_DOT_MAX_RADIUS = 8
LOW_NOTE_DOT_MIN_RADIUS = 3
LOW_NOTE_DOT_MAX_RADIUS = 8
DURATION_LINE_MIN_LENGTH = 10
DURATION_LINE_MAX_LENGTH = 100
DURATION_LINE_THICKNESS = 2
SLUR_MIN_LENGTH = 20
SLUR_MAX_LENGTH = 200
SLUR_THICKNESS = 3
BAR_LINE_MIN_LENGTH = 50
BAR_LINE_THICKNESS = 2

# Note pitch mapping (jianpu to staff position)
# In jianpu: 1=do, 2=re, 3=mi, 4=fa, 5=sol, 6=la, 7=ti
# Without octave marks, middle octave (C4-D5)
JIANPU_TO_PITCH = {
    "1": "C4", "2": "D4", "3": "E4", "4": "F4",
    "5": "G4", "6": "A4", "7": "B4",
    "0": None  # rest
}

# Default time signature
DEFAULT_BEAT_COUNT = 4
DEFAULT_BEAT_TYPE = 4

# MusicXML settings
MUSICXML_DIVISIONS = 480  # standard
DEFAULT_TEMPO = 90

# Debug settings
DEBUG = False
SAVE_INTERMEDIATE = False
