import cv2
import numpy as np


def tight_plate_regions(image, bounds):
    """Propose bright rectangular plates inside the detector neighborhood."""
    left, top, right, bottom = bounds
    gray = cv2.cvtColor(np.asarray(image.crop(bounds).convert("RGB")), cv2.COLOR_RGB2GRAY)
    height, width = gray.shape
    if width < 24 or height < 7:
        return []
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(5, width // 18), 3))
    candidates = []
    for threshold in (100, 145, 190, 225):
        mask = cv2.morphologyEx(cv2.inRange(gray, threshold, 255), cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if w < max(24, width * 0.18) or h < 7 or not 2.4 <= w / h <= 6.8:
                continue
            if cv2.contourArea(contour) / (w * h) < 0.58:
                continue
            if x == 0 or y == 0 or x + w >= width or y + h >= height:
                continue
            margin = max(1, h // 10)
            region = (left + x - margin, top + y - margin,
                      left + x + w + margin, top + y + h + margin)
            candidates.append((w * h, region))
    candidates.sort(reverse=True)
    unique = []
    for _, box in candidates:
        if all(max(abs(a - b) for a, b in zip(box, prior)) > 5 for prior in unique):
            unique.append(box)
        if len(unique) == 10:
            break
    return unique


def text_plate_regions(image, bounds):
    """Propose plate-sized clusters of dark, regularly spaced strokes."""
    left, top, right, bottom = bounds
    gray = cv2.cvtColor(np.asarray(image.crop(bounds).convert("RGB")), cv2.COLOR_RGB2GRAY)
    height, width = gray.shape
    if width < 24 or height < 7:
        return []
    boxes = []
    for scale in (11, 21, 35):
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (scale, 7))
        dark = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
        edges = cv2.Sobel(dark, cv2.CV_32F, 1, 0)
        edges = cv2.convertScaleAbs(edges)
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        _, mask = cv2.threshold(edges, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 5), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if w < 36 or h < 8 or not 2.0 <= w / h <= 8 or w > 0.9 * width:
                continue
            if cv2.contourArea(contour) < 0.35 * w * h:
                continue
            px, py = max(3, h // 3), max(2, h // 5)
            boxes.append((max(left, left + x - px), max(top, top + y - py),
                          min(right, left + x + w + px), min(bottom, top + y + h + py)))
    return boxes
