"""Deteksi awal balok berwarna dengan segmentasi LAB dan kontur."""
import cv2
import numpy as np


def detect_color_blocks(frame, colors, min_area=500):
    """Mengembalikan daftar objek dengan kelas, pusat piksel, dan kontur."""
    if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("Citra BGR tidak valid.")

    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    kernel = np.ones((3, 3), dtype=np.uint8)
    detections = []

    for label, config in colors.items():
        lower = np.array(config["lower"], dtype=np.uint8)
        upper = np.array(config["upper"], dtype=np.uint8)
        mask = cv2.inRange(lab, lower, upper)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        # findContours mengembalikan 3 nilai di OpenCV 3, 2 di versi berikutnya.
        contours = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )[-2]

        for contour in contours:
            area = cv2.contourArea(contour)
            if area < min_area:
                continue
            perimeter = cv2.arcLength(contour, True)
            polygon = cv2.approxPolyDP(contour, 0.03 * perimeter, True)
            if len(polygon) != 4 or not cv2.isContourConvex(polygon):
                continue
            moments = cv2.moments(contour)
            if moments["m00"] == 0:
                continue
            u = int(round(moments["m10"] / moments["m00"]))
            v = int(round(moments["m01"] / moments["m00"]))
            detections.append({
                "label": label,
                "center_px": (u, v),
                "area_px2": float(area),
                "bbox": tuple(int(n) for n in cv2.boundingRect(contour)),
            })

    return sorted(detections, key=lambda item: item["center_px"][0])


def annotate(frame, detections, colors):
    """Menggambar hasil deteksi tanpa mengubah citra asli."""
    result = frame.copy()
    for obj in detections:
        x, y, w, h = obj["bbox"]
        u, v = obj["center_px"]
        color = tuple(colors[obj["label"]]["bgr"])
        cv2.rectangle(result, (x, y), (x + w - 1, y + h - 1), color, 2)
        cv2.circle(result, (u, v), 4, (20, 20, 20), -1)
        text = "{} ({}, {})".format(obj["label"], u, v)
        origin = (x, max(16, y - 8))
        cv2.putText(result, text, origin, cv2.FONT_HERSHEY_SIMPLEX,
                    0.48, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(result, text, origin, cv2.FONT_HERSHEY_SIMPLEX,
                    0.48, (255, 255, 255), 1, cv2.LINE_AA)
    return result
