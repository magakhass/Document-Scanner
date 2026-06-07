"""
test_pipeline.py
Generates a synthetic 'photo of a document on a desk' (a clean page with
text-like bars, perspective-warped onto a noisy background), then runs the
full processing branch and saves every stage to ./test_output/.

Run:  python test_pipeline.py
"""

import os
import sys
 
# Make the project root importable no matter which directory you launch from.
# (tests/ is one level below the root, so go up one folder and add it to the path.)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
 
import cv2
import numpy as np
 
from src.scan_pipeline import scan_document


def make_clean_page(w=600, h=800):
    """A white page with a title bar and several text-line bars."""
    page = np.full((h, w, 3), 250, dtype=np.uint8)
    # title block
    cv2.rectangle(page, (50, 50), (w - 50, 110), (40, 40, 40), -1)
    # paragraphs of "text" lines
    y = 170
    for block in range(4):
        for line in range(5):
            x2 = w - 60 - (40 if line == 4 else 0)  # last line shorter
            cv2.rectangle(page, (60, y), (x2, y + 14), (60, 60, 60), -1)
            y += 30
        y += 40
    return page


def warp_onto_background(page, canvas=(1000, 1300)):
    """Place the page into a larger noisy background with a perspective tilt."""
    bg_w, bg_h = canvas
    # textured background (desk-ish)
    bg = np.random.randint(90, 150, (bg_h, bg_w, 3), dtype=np.uint8)
    bg = cv2.GaussianBlur(bg, (15, 15), 0)

    ph, pw = page.shape[:2]
    src = np.array([[0, 0], [pw, 0], [pw, ph], [0, ph]], dtype="float32")
    # tilted destination corners inside the canvas
    dst = np.array(
        [[230, 180], [780, 120], [860, 1080], [180, 1010]], dtype="float32"
    )
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(page, M, (bg_w, bg_h), borderValue=(0, 0, 0))
    mask = cv2.warpPerspective(
        np.full((ph, pw), 255, np.uint8), M, (bg_w, bg_h)
    )
    bg[mask > 0] = warped[mask > 0]
    # mild global shadow gradient to stress the enhancer
    grad = np.tile(np.linspace(0.6, 1.0, bg_w), (bg_h, 1))
    bg = (bg * grad[..., None]).astype(np.uint8)
    return bg


def main():
    os.makedirs("test_output", exist_ok=True)
    page = make_clean_page()
    photo = warp_onto_background(page)
    cv2.imwrite("test_output/00_input.png", photo)

    result = scan_document(photo)

    cv2.imwrite("test_output/01_enhanced.png", result.enhanced)
    cv2.imwrite("test_output/02_detected.png", result.detected_overlay)
    cv2.imwrite("test_output/03_warped.png", result.warped)
    cv2.imwrite("test_output/04_scan.png", result.scan)
    cv2.imwrite("test_output/05_regions.png", result.region_overlay)

    print("document_found :", result.document_found)
    print("corners (tl,tr,br,bl):")
    print(result.corners.astype(int))
    print("regions detected:", len(result.regions))
    print("warped size    :", result.warped.shape[1], "x", result.warped.shape[0])
    print("timings (ms)   :")
    for k, v in result.timings_ms.items():
        print(f"    {k:10s} {v:7.1f}")
    print(f"    {'TOTAL':10s} {result.total_ms:7.1f}")
    print("\nSaved stage images to ./test_output/")


if __name__ == "__main__":
    main()