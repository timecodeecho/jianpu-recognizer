"""JianpuRecognizer - Main CLI entry point.

Recognizes jianpu (simplified Chinese music notation) from images
and generates MusicXML files.
"""

import argparse
import sys
from pathlib import Path

import cv2
from PIL import Image
import numpy as np

from modules import preprocessor, watermark, ocr_recognizer, geometry_detector, symbol_parser, musicxml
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
        "--no-tilt-correction",
        action="store_true",
        help="Disable automatic tilt correction"
    )

    parser.add_argument(
        "--gpu",
        action="store_true",
        help="Use GPU for OCR (requires CUDA)"
    )

    parser.add_argument(
        "--visualize",
        "-v",
        action="store_true",
        help="Save visualization of detected elements"
    )

    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose output"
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

    # Step 1: Preprocess image
    if args.verbose:
        print("\n[1/6] Preprocessing image...")

    preprocess_result = preprocessor.preprocess_image(
        str(input_path),
        output_dir if config.SAVE_INTERMEDIATE else None
    )

    gray = preprocess_result["gray"]
    binary = preprocess_result["binary"]
    tilt_angle = preprocess_result["tilt_angle"]

    if args.verbose:
        print(f"  - Tilt angle detected: {tilt_angle:.2f} degrees")

    # Save preprocessed binary
    preprocessor.ImagePreprocessor().save_image(binary, output_dir / f"{input_path.stem}_binary.png")

    # Step 2: Remove watermark
    if args.verbose:
        print("\n[2/6] Removing watermark...")

    # First call to detect if watermark exists
    _, had_watermark = watermark.remove_watermark(str(input_path), None)

    # Then process with output directory if needed
    clean_img, _ = watermark.remove_watermark(
        str(input_path),
        output_dir if had_watermark else None
    )

    if args.verbose:
        print(f"  - Watermark detected and removed: {had_watermark}")

    # Save cleaned image
    clean_output = output_dir / f"{input_path.stem}_no_watermark.png"
    watermark.WatermarkRemover().save_result(clean_img, clean_output)
    if args.verbose:
        print(f"  - Saved: {clean_output}")

    # Step 3: OCR recognition (on cleaned image for better results)
    if args.verbose:
        print("\n[3/6] Running OCR recognition...")

    # Use cleaned image for OCR
    ocr_results = ocr_recognizer.recognize_from_image(clean_img, use_gpu=args.gpu)

    # Recalibrate bboxes using actual pixel content (tighten boxes)
    ocr_results["numbers"] = ocr_recognizer.recalibrate_bboxes(clean_img, ocr_results["numbers"])

    if args.verbose:
        numbers = ocr_results.get("numbers", [])
        print(f"  - Found {len(numbers)} numbers")
        if ocr_results.get("time_signature"):
            ts = ocr_results["time_signature"]
            print(f"  - Time signature: {ts['beat_count']}/{ts['beat_type']}")
        else:
            print(f"  - Time signature: Not detected (using default 4/4)")
        if ocr_results.get("key_signature"):
            ks = ocr_results["key_signature"]
            print(f"  - Key signature: {ks['note_number']}={ks['key']}")

    # Step 4: Geometry detection (guided by OCR results)
    if args.verbose:
        print("\n[4/6] Detecting geometric features...")

    # Pass OCR numbers for guided local search
    ocr_numbers = ocr_results.get("numbers", [])

    # Sort numbers by X position (left to right) for consistent indexing
    # Also filter numbers that are too far from the main Y band (handle multi-row scores)
    if ocr_numbers:
        # Get Y positions to identify the main staff line
        y_positions = []
        for num in ocr_numbers:
            bbox = num.get("bbox")
            if bbox is None:
                continue
            # Handle both list and numpy array formats
            try:
                if hasattr(bbox, 'flatten'):
                    flat = bbox.flatten()
                    if len(flat) >= 8:
                        ys = [flat[1], flat[3], flat[5], flat[7]]
                    else:
                        continue
                else:
                    if len(bbox) >= 4:
                        ys = [p[1] for p in bbox]
                    else:
                        continue
                y_positions.append((num, sum(ys) / 4))
            except:
                continue

        if y_positions:
            # Find the most common Y level (mode-like)
            y_sorted = sorted([y for _, y in y_positions])
            main_y = y_sorted[len(y_sorted) // 2]  # Median Y

            # Filter numbers that are within 40px of the main Y level (strict)
            filtered_numbers = []
            for num, y in y_positions:
                if abs(y - main_y) < 40:  # Strict threshold for single staff line
                    filtered_numbers.append(num)

            # Sort by X position
            def get_bbox_x(num):
                bbox = num.get("bbox")
                if bbox is None:
                    return 0
                try:
                    if hasattr(bbox, 'flatten'):
                        flat = bbox.flatten()
                        if len(flat) >= 8:
                            xs = [flat[0], flat[2], flat[4], flat[6]]
                            return min(xs)
                    else:
                        if len(bbox) >= 4:
                            xs = [p[0] for p in bbox]
                            return min(xs)
                except:
                    pass
                return 0

            ocr_numbers = sorted(filtered_numbers, key=get_bbox_x)

    geometry_results = geometry_detector.detect_geometry(binary, ocr_numbers)

    if args.verbose:
        print(f"  - High dots: {len(geometry_results.get('high_note_dots', []))}")
        print(f"  - Low dots: {len(geometry_results.get('low_note_dots', []))}")
        print(f"  - Duration lines: {len(geometry_results.get('duration_lines', []))}")
        print(f"  - Bar lines: {len(geometry_results.get('bar_lines', []))}")

    # Debug: Print detection report
    if args.verbose:
        print("\n--- Debug Detection Report ---")
        print(f"{'Num':<4} | {'X':<6} | {'DurLines':<8} | {'HighDots':<8} | {'LowDots':<8}")
        print("-" * 45)

        # Count geometry per number
        high_dots = geometry_results.get("high_note_dots", [])
        low_dots = geometry_results.get("low_note_dots", [])
        duration_lines = geometry_results.get("duration_lines", [])

        for i, num in enumerate(ocr_numbers):
            bbox = num.get("bbox", [])
            if len(bbox) >= 4:
                cx = int(sum(p[0] for p in bbox) / 4)
                cy = int(sum(p[1] for p in bbox) / 4)
            else:
                cx, cy = 0, 0

            # Count nearby geometry
            nearby_dur = sum(1 for l in duration_lines if abs(l.get("y1", 0) - cy) < 30 and abs(l.get("x1", 0) - cx) < 20)
            nearby_high = sum(1 for d in high_dots if abs(d.get("y", 0) - cy) < 30)
            nearby_low = sum(1 for d in low_dots if abs(d.get("y", 0) - cy) < 30)

            print(f"{num.get('value', '?'):<4} | {cx:<6} | {nearby_dur:<8} | {nearby_high:<8} | {nearby_low:<8}")
        print("-" * 45)

    # Debug: Save overlay image
    detector = geometry_detector.GeometryDetector()
    overlay_img = detector.create_debug_overlay(clean_img, ocr_numbers, geometry_results)
    overlay_output = output_dir / f"{input_path.stem}_debug_overlay.png"
    cv2.imwrite(str(overlay_output), overlay_img)
    if args.verbose:
        print(f"  - Debug overlay saved: {overlay_output}")

    # Save visualization if requested
    if args.visualize:
        vis_img = detector.visualize_detection(binary, geometry_results)
        vis_output = output_dir / f"{input_path.stem}_visualized.png"
        # Convert BGR to RGB for PIL
        vis_rgb = cv2.cvtColor(vis_img, cv2.COLOR_BGR2RGB)
        Image.fromarray(vis_rgb).save(vis_output)
        if args.verbose:
            print(f"  - Visualization saved: {vis_output}")

    # Step 5: Symbol parsing
    if args.verbose:
        print("\n[5/6] Parsing symbols...")

    parsed_data = symbol_parser.parse_symbols(ocr_results, geometry_results)

    notes = parsed_data.get("notes", [])
    if args.verbose:
        print(f"  - Parsed {len(notes)} notes")

    # Step 6: Generate MusicXML
    if args.verbose:
        print("\n[6/6] Generating MusicXML...")

    musicxml_output = output_dir / f"{input_path.stem}.musicxml"
    musicxml.generate_musicxml(parsed_data, str(musicxml_output))

    if args.verbose:
        print(f"  - Saved: {musicxml_output}")

    # Summary
    print("\n" + "=" * 50)
    print("Processing complete!")
    print("=" * 50)
    print(f"\nOutput files:")
    print(f"  - Cleaned image: {clean_output.name}")
    print(f"  - MusicXML: {musicxml_output.name}")
    print(f"\nOutput directory: {output_dir}")

    if not ocr_results.get("time_signature"):
        print("\nNote: No time signature detected. Default 4/4 used.")
        print("      Edit the MusicXML file to change time signature.")


if __name__ == "__main__":
    main()
