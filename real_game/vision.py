"""Reusable OpenCV helpers for visible-screen colour and motion analysis.

These helpers operate only on screenshot pixels. They do not inspect game memory
or send input to any application.
"""
from __future__ import annotations

from typing import Iterable

import cv2
import numpy as np


def hsv_mask(frame: np.ndarray, lower: Iterable[int], upper: Iterable[int]) -> np.ndarray:
    """Return a binary mask for an HSV range; supports hue ranges crossing 179→0."""
    if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("frame must be a non-empty BGR image")
    low = np.asarray(tuple(lower), dtype=np.int16)
    high = np.asarray(tuple(upper), dtype=np.int16)
    if low.shape != (3,) or high.shape != (3,):
        raise ValueError("HSV bounds must each contain exactly three values")
    if np.any(low[1:] > high[1:]) or np.any(low < 0) or np.any(high > (179, 255, 255)):
        raise ValueError("Invalid HSV bounds")
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    if low[0] <= high[0]:
        return cv2.inRange(hsv, low.astype(np.uint8), high.astype(np.uint8))
    first_low = np.array([0, low[1], low[2]], dtype=np.uint8)
    first_high = high.astype(np.uint8)
    second_low = low.astype(np.uint8)
    second_high = np.array([179, high[1], high[2]], dtype=np.uint8)
    return cv2.bitwise_or(cv2.inRange(hsv, first_low, first_high),
                          cv2.inRange(hsv, second_low, second_high))


def find_color_objects(mask: np.ndarray, min_area: float = 25.0) -> list[dict[str, float | int]]:
    """Find external blobs and return their boxes, areas and pixel centroids."""
    if mask is None or mask.ndim != 2:
        raise ValueError("mask must be a single-channel binary image")
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    objects: list[dict[str, float | int]] = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < min_area:
            continue
        x, y, width, height = cv2.boundingRect(contour)
        moments = cv2.moments(contour)
        if moments["m00"] == 0:
            continue
        objects.append({
            "x": int(x), "y": int(y), "width": int(width), "height": int(height),
            "area": area, "center_x": float(moments["m10"] / moments["m00"]),
            "center_y": float(moments["m01"] / moments["m00"]),
        })
    return sorted(objects, key=lambda item: float(item["area"]), reverse=True)


def motion_mask(frame: np.ndarray, previous_gray: np.ndarray | None,
                threshold: int = 18) -> tuple[np.ndarray, int, np.ndarray]:
    """Return thresholded frame difference, changed-pixel count and current gray frame."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if previous_gray is None or previous_gray.shape != gray.shape:
        empty = np.zeros_like(gray)
        return empty, 0, gray
    delta = cv2.absdiff(previous_gray, gray)
    mask = cv2.threshold(delta, int(threshold), 255, cv2.THRESH_BINARY)[1]
    return mask, int(cv2.countNonZero(mask)), gray


def annotate_objects(frame: np.ndarray, objects: list[dict[str, float | int]]) -> np.ndarray:
    """Draw generic candidate-object boxes and centres onto a copy of a BGR frame."""
    output = frame.copy()
    for index, item in enumerate(objects, start=1):
        x, y = int(item["x"]), int(item["y"])
        width, height = int(item["width"]), int(item["height"])
        center = (int(float(item["center_x"])), int(float(item["center_y"])))
        cv2.rectangle(output, (x, y), (x + width, y + height), (40, 220, 40), 2)
        cv2.circle(output, center, 3, (0, 80, 255), -1)
        cv2.putText(output, f"#{index} {float(item['area']):.0f}px",
                    (x, max(16, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (40, 220, 40), 1)
    return output
