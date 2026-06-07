# Find the four corners of the largest page-like quadrilateral in the image.
import cv2
import numpy as np

from .utils import resize_to_height, to_gray, full_frame_corners
from .perspective import order_points


def find_document_contour(image, work_height=500, min_area_frac=0.15):
    # Return (corners (4,2) float32 in original coords, found_bool)
    small, ratio = resize_to_height(image, work_height)
    gray = to_gray(small)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    edged = cv2.Canny(gray, 75, 200)
    # close 1-2px gaps in the border so the contour is continuous
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    edged = cv2.morphologyEx(edged, cv2.MORPH_CLOSE, kernel)

    cnts, _ = cv2.findContours(
        edged, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
    )
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:5]

    frame_area = small.shape[0] * small.shape[1]
    doc = None
    for c in cnts:
        if cv2.contourArea(c) < min_area_frac * frame_area:
            continue
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4:
            doc = approx
            break

    if doc is None:
        # fallback: treat the whole frame as the document
        return full_frame_corners(image), False

    corners = doc.reshape(4, 2).astype("float32") * ratio
    return order_points(corners), True


def draw_contour(image, corners, color=(0, 255, 0), thickness=3):
    # Return a copy of image with the detected quadrilateral drawn on it
    out = image.copy()
    pts = corners.astype(int).reshape(-1, 1, 2)
    cv2.polylines(out, [pts], isClosed=True, color=color, thickness=thickness)
    return out