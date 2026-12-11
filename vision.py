"""Rectification, classical demo baselines and checkpoint-backed inference."""

from dataclasses import dataclass
from io import BytesIO

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

WIDTH, HEIGHT = 420, 590
CLASSES = ("Surface scratch", "Edge whitening", "Corner wear")
MAX_PIXELS = 28_000_000


@dataclass(frozen=True)
class Defect:
    label: str
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float | None = None


@dataclass(frozen=True)
class Inspection:
    card: np.ndarray
    defects: list[Defect]
    ratios: tuple[float, float] | None
    frame: tuple[int, int, int, int] | None
    warnings: list[str]


def decode_image(data: bytes) -> np.ndarray:
    try:
        with Image.open(BytesIO(data)) as image:
            if image.width * image.height > MAX_PIXELS or min(image.size) < 70:
                raise ValueError("Use a scan at least 70 px on each side and under 28 megapixels.")
            rgb = np.array(ImageOps.exif_transpose(image).convert("RGB"))
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise ValueError("This file could not be opened as an image.") from error
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def encode_png(card: np.ndarray) -> bytes:
    ok, encoded = cv2.imencode(".png", card)
    if not ok:
        raise ValueError("The card image could not be encoded.")
    return encoded.tobytes()


def _select_quad(image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    scale = min(1.0, 1100 / max(height, width))
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    light = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    margin = max(2, min(light.shape) // 40)
    edges = np.concatenate((light[:margin].ravel(), light[-margin:].ravel(),
                            light[:, :margin].ravel(), light[:, -margin:].ravel()))
    delta = np.abs(light.astype(np.float32) - np.median(edges))
    foreground = (delta > max(14, np.median(np.abs(edges - np.median(edges))) * 3)).astype(np.uint8)
    foreground = cv2.morphologyEx(foreground, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    outlines = cv2.Canny(cv2.GaussianBlur(light, (5, 5), 0), 45, 120)
    outlines = cv2.morphologyEx(outlines, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    for mask in (foreground, outlines):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:8]:
            area = cv2.contourArea(contour)
            if not .18 < area / light.size < .98:
                continue
            quad = cv2.approxPolyDP(contour, .025 * cv2.arcLength(contour, True), True)
            if len(quad) != 4 or not cv2.isContourConvex(quad):
                continue
            points = quad.reshape(-1, 2).astype(np.float32)
            ys = points[np.argsort(points[:, 1])]
            top = ys[:2][np.argsort(ys[:2, 0])]
            bottom = ys[2:][np.argsort(ys[2:, 0])]
            tl, tr = top
            bl, br = bottom
            aspect = (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / (
                np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)
            )
            if .52 < aspect < .90:
                return np.array([tl, tr, br, bl], np.float32) / scale
    raise ValueError("Card outline unavailable. Try a portrait scan against a plain background, or use the cropped-image option.")


def rectify(image: np.ndarray, cropped: bool = False) -> np.ndarray:
    if cropped:
        return cv2.resize(image, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    target = np.array([[0, 0], [WIDTH - 1, 0], [WIDTH - 1, HEIGHT - 1],
                       [0, HEIGHT - 1]], dtype=np.float32)
    transform = cv2.getPerspectiveTransform(_select_quad(image), target)
    return cv2.warpPerspective(image, transform, (WIDTH, HEIGHT))


def _border(profile: np.ndarray) -> tuple[int, int] | None:
    length = len(profile)
    lo, hi = int(length * .024), int(length * .18)
    smoothed = cv2.GaussianBlur(profile.reshape(-1, 1).astype(np.float32), (1, 7), 0).ravel()
    gradient = np.abs(np.diff(smoothed))
    left = lo + int(np.argmax(gradient[lo:hi]))
    right = length - hi + int(np.argmax(gradient[length - hi:length - lo]))
    if min(gradient[left], gradient[right]) < 3:
        return None
    return left + 1, right + 1


def printed_frame(card: np.ndarray) -> tuple[int, int, int, int] | None:
    gray = cv2.cvtColor(card, cv2.COLOR_BGR2GRAY)
    horizontal = _border(np.median(gray[HEIGHT // 3:HEIGHT * 2 // 3], axis=0))
    vertical = _border(np.median(gray[:, WIDTH // 3:WIDTH * 2 // 3], axis=1))
    if horizontal is None or vertical is None:
        return None
    return horizontal[0], vertical[0], horizontal[1], vertical[1]


def demo_defects(card: np.ndarray) -> list[Defect]:
    """Locate unnaturally white marks on the synthetic material."""
    mask = (card.min(axis=2) > 228).astype(np.uint8)
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
    _, _, stats, centres = cv2.connectedComponentsWithStats(mask)
    defects = []
    for (x, y, width, height, area), (cx, cy) in zip(stats[1:], centres[1:]):
        if not 48 <= area <= 2500 or max(width, height) < 10:
            continue
        tx, ty = min(cx, WIDTH - cx) / WIDTH, min(cy, HEIGHT - cy) / HEIGHT
        if tx < .10 and ty < .10:
            label = CLASSES[2]
        elif tx < .05 or ty < .05:
            label = CLASSES[1]
        elif .10 < tx and .12 < ty and max(width, height) >= 22:
            label = CLASSES[0]
        else:
            continue
        defects.append(Defect(label, max(0, int(x) - 5), max(0, int(y) - 5),
                              min(WIDTH, int(x + width) + 5), min(HEIGHT, int(y + height) + 5)))
    return sorted(defects, key=lambda defect: (CLASSES.index(defect.label), defect.y1))


def inspect_card(image, *, cropped=False, detector=None, regressor=None, threshold=.25) -> Inspection:
    card = rectify(image, cropped)
    frame = printed_frame(card)
    warnings = []
    gray = cv2.cvtColor(card, cv2.COLOR_BGR2GRAY)
    if (card.min(axis=2) > 245).mean() > .02:
        warnings.append("Glare may conceal marks or produce false detections.")
    if np.percentile(gray, 70) < 48:
        warnings.append("Low light reduces border and defect visibility.")
    ratios = None
    if frame:
        x, y, right, bottom = frame
        ratios = x / (x + WIDTH - right), y / (y + HEIGHT - bottom)
    elif regressor is None:
        warnings.append("Print margins were ambiguous. Confirm centring in the review.")
    if regressor is not None:
        from model import predict_centring
        ratios = predict_centring(regressor, card)
    if detector is None:
        defects = demo_defects(card)
    else:
        prediction = detector.predict(card, conf=threshold, imgsz=512, verbose=False)[0]
        defects = []
        for row in prediction.boxes.data.cpu().tolist():
            x1, y1, x2, y2, confidence, index = row
            if int(index) not in range(len(CLASSES)):
                continue
            left, top = max(0, round(x1)), max(0, round(y1))
            right, bottom = min(WIDTH, round(x2)), min(HEIGHT, round(y2))
            if left < right and top < bottom:
                defects.append(Defect(CLASSES[int(index)], left, top, right, bottom, confidence))
    return Inspection(card, defects, ratios, frame, warnings)
