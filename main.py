"""JianpuRecognizer - Main CLI entry point.

Recognizes jianpu (simplified Chinese music notation) from images
and generates MusicXML files.

This version uses the 6-stage pipeline:
- Stage 0: Watermark removal
- Stage 1: Symbol detection
- Stage 2: Note composition
- Stage 3: Bar composition
- Stage 4: Row composition
- Stage 5: MusicXML output
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

# Import new stages module
from stages import process_image

# Import config
import config


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="JianpuRecognizer - Recognize jianpu from images and generate MusicXML"
    )

    parser.add_argument(
        "input",
        help="Input image file (PNG, JPG, JPEG, BMP)"
    )

    parser.add_argument(
        "--output-dir", "-o",
        default="./output",
        help="Output directory (default: ./output)"
    )

    parser.add_argument(
        "--gpu",
        action="store_true",
        help="Use GPU for OCR (requires CUDA)"
    )

    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose output"
    )

    # Pipeline options
    parser.add_argument(
        "--beat-count",
        type=int,
        default=4,
        help="Number of beats per bar (default: 4)"
    )

    parser.add_argument(
        "--beat-type",
        type=int,
        default=4,
        help="Note type for one beat (default: 4 = quarter)"
    )

    parser.add_argument(
        "--tempo",
        type=int,
        default=90,
        help="Tempo in BPM (default: 90)"
    )

    parser.add_argument(
        "--no-debug",
        action="store_true",
        help="Disable debug overlay output"
    )

    return parser.parse_args()


def validate_input(image_path: str) -> bool:
    """Validate input image file.

    Args:
        image_path: Path to input image.

    Returns:
        True if valid, False otherwise.
    """
    path = Path(image_path)

    if not path.exists():
        print(f"Error: Input file not found: {image_path}")
        return False

    if path.suffix.lower() not in config.IMAGE_EXTENSIONS:
        print(f"Error: Unsupported file format. Supported: {', '.join(config.IMAGE_EXTENSIONS)}")
        return False

    return True


def main():
    """Main entry point."""
    args = parse_args()

    # Validate input
    if not validate_input(args.input):
        sys.exit(1)

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.verbose:
        print(f"Processing: {input_path}")
        print(f"Output directory: {output_dir}")
        print(f"Time signature: {args.beat_count}/{args.beat_type}")
        print(f"Tempo: {args.tempo} BPM")

    # Run pipeline
    result = process_image(
        image_path=str(input_path),
        output_dir=output_dir,
        beat_count=args.beat_count,
        beat_type=args.beat_type,
        tempo=args.tempo,
        save_debug=not args.no_debug
    )

    if not result.success:
        print(f"Error: {result.error}")
        sys.exit(1)

    if args.verbose:
        print(f"\nStages completed: {', '.join(result.stages_completed)}")
        print(f"Notes detected: {len(result.note_result.notes)}")
        print(f"Bars detected: {result.bar_result.bar_count}")
        print(f"Rows detected: {result.row_result.row_count}")

    # Summary
    print("\n" + "=" * 50)
    print("Processing complete!")
    print("=" * 50)
    print(f"\nOutput files:")
    if result.musicxml_path:
        print(f"  - MusicXML: {result.musicxml_path.name}")
    for stage, path in result.debug_outputs.items():
        print(f"  - {stage}: {path.name}")
    print(f"\nOutput directory: {output_dir}")


if __name__ == "__main__":
    main()
