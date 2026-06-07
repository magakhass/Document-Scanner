# Run the processing pipeline on a real photo from disk.
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import cv2

from src.scan_pipeline import scan_document


def main():
    if len(sys.argv) < 2:
        print("Usage: python run_on_image.py <image_path> [output_folder]")
        sys.exit(1)

    image_path = sys.argv[1]
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "sample_output"

    if not os.path.exists(image_path):
        print(f"File not found: {image_path}")
        sys.exit(1)

    image = cv2.imread(image_path) # reads as BGR
    if image is None:
        print(f"Could not read image (unsupported format?): {image_path}")
        sys.exit(1)

    os.makedirs(out_dir, exist_ok=True)
    result = scan_document(image)

    cv2.imwrite(os.path.join(out_dir, "00_input.png"), result.original)
    cv2.imwrite(os.path.join(out_dir, "01_enhanced.png"), result.enhanced)
    cv2.imwrite(os.path.join(out_dir, "02_detected.png"), result.detected_overlay)
    cv2.imwrite(os.path.join(out_dir, "03_warped.png"), result.warped)
    cv2.imwrite(os.path.join(out_dir, "04_scan.png"), result.scan)
    cv2.imwrite(os.path.join(out_dir, "05_regions.png"), result.region_overlay)

    print(f"input size     : {image.shape[1]} x {image.shape[0]}")
    print(f"document_found : {result.document_found}")
    if not result.document_found:
        print("  (no page boundary found — used the full frame as fallback)")
    print(f"regions        : {len(result.regions)}")
    print(f"total time     : {result.total_ms:.0f} ms")
    print(f"saved stages to: {os.path.abspath(out_dir)}/")


if __name__ == "__main__":
    main()