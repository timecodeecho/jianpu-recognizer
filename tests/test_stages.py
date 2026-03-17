"""Unit tests for stages module."""

import pytest
import numpy as np
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))


class TestStage0Imports:
    """Test stage 0 imports."""

    def test_import_watermark_remover(self):
        """Test watermark remover can be imported."""
        from stages import WatermarkRemover
        assert WatermarkRemover is not None

    def test_import_remove_watermark_function(self):
        """Test remove_watermark function can be imported."""
        from stages import remove_watermark
        assert remove_watermark is not None


class TestStage1Imports:
    """Test stage 1 imports."""

    def test_import_symbol_detector(self):
        """Test symbol detector can be imported."""
        from stages import SymbolDetector
        assert SymbolDetector is not None

    def test_import_detect_symbols_function(self):
        """Test detect_symbols function can be imported."""
        from stages import detect_symbols
        assert detect_symbols is not None


class TestStage2Imports:
    """Test stage 2 imports."""

    def test_import_note_composer(self):
        """Test note composer can be imported."""
        from stages import NoteComposer
        assert NoteComposer is not None


class TestStage3Imports:
    """Test stage 3 imports."""

    def test_import_bar_composer(self):
        """Test bar composer can be imported."""
        from stages import BarComposer
        assert BarComposer is not None


class TestStage4Imports:
    """Test stage 4 imports."""

    def test_import_row_composer(self):
        """Test row composer can be imported."""
        from stages import RowComposer
        assert RowComposer is not None


class TestStage5Imports:
    """Test stage 5 imports."""

    def test_import_musicxml_generator(self):
        """Test musicxml generator can be imported."""
        from stages import MusicXMLGenerator
        assert MusicXMLGenerator is not None

    def test_import_generate_musicxml_function(self):
        """Test generate_musicxml function can be imported."""
        from stages import generate_musicxml
        assert generate_musicxml is not None


class TestPipelineImports:
    """Test pipeline imports."""

    def test_import_pipeline(self):
        """Test pipeline can be imported."""
        from stages import JianpuPipeline
        assert JianpuPipeline is not None

    def test_import_process_image(self):
        """Test process_image function can be imported."""
        from stages import process_image
        assert process_image is not None

    def test_import_pipeline_result(self):
        """Test PipelineResult can be imported."""
        from stages import PipelineResult
        assert PipelineResult is not None


class TestWatermarkRemover:
    """Test watermark remover functionality."""

    def test_create_instance(self):
        """Test creating watermark remover instance."""
        from stages import WatermarkRemover
        remover = WatermarkRemover()
        assert remover is not None

    def test_default_thresholds(self):
        """Test default HSV thresholds."""
        from stages import WatermarkRemover
        remover = WatermarkRemover()
        assert remover.lower_black is not None
        assert remover.upper_black is not None


class TestNoteComposer:
    """Test note composer functionality."""

    def test_create_instance(self):
        """Test creating note composer instance."""
        from stages import NoteComposer
        composer = NoteComposer()
        assert composer is not None

    def test_duration_map(self):
        """Test duration mapping."""
        from stages import NoteComposer
        composer = NoteComposer()
        assert composer._get_duration(0) == 4   # No line = quarter
        assert composer._get_duration(1) == 8   # One line = eighth
        assert composer._get_duration(2) == 16  # Two lines = sixteenth
        assert composer._get_duration(3) == 32  # Three lines = thirty-second


class TestBarComposer:
    """Test bar composer functionality."""

    def test_create_instance(self):
        """Test creating bar composer instance."""
        from stages import BarComposer
        composer = BarComposer()
        assert composer is not None

    def test_default_time_signature(self):
        """Test default time signature."""
        from stages import BarComposer
        composer = BarComposer()
        assert composer.beat_count == 4
        assert composer.beat_type == 4


class TestRowComposer:
    """Test row composer functionality."""

    def test_create_instance(self):
        """Test creating row composer instance."""
        from stages import RowComposer
        composer = RowComposer()
        assert composer is not None


class TestMusicXMLGenerator:
    """Test MusicXML generator functionality."""

    def test_create_instance(self):
        """Test creating musicxml generator instance."""
        from stages import MusicXMLGenerator
        generator = MusicXMLGenerator()
        assert generator is not None

    def test_default_settings(self):
        """Test default settings."""
        from stages import MusicXMLGenerator
        generator = MusicXMLGenerator()
        assert generator.beat_count == 4
        assert generator.beat_type == 4
        assert generator.tempo == 90


class TestPipeline:
    """Test pipeline functionality."""

    def test_create_instance(self):
        """Test creating pipeline instance."""
        from stages import JianpuPipeline
        pipeline = JianpuPipeline()
        assert pipeline is not None

    def test_custom_settings(self):
        """Test pipeline with custom settings."""
        from stages import JianpuPipeline
        pipeline = JianpuPipeline(beat_count=3, beat_type=4, tempo=120)
        assert pipeline.beat_count == 3
        assert pipeline.beat_type == 4
        assert pipeline.tempo == 120


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
