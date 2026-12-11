"""Generate original sample cards with known defect boxes and print margins."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import random

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from vision import CLASSES, HEIGHT as H, WIDTH as W, Defect

ASSETS = Path(__file__).resolve().parent / "assets"


@dataclass(frozen=True)
class Sample:
    file: str
    title: str
    art: str
    number: str
    ink: tuple[int, int, int]


SAMPLES = (
    Sample("ORBITAL-017.png", "Whirlpool", "whirlpool.jpg", "017", (178, 186, 244)),
    Sample("ORBITAL-042.png", "Pillars", "pillars.jpg", "042", (233, 179, 125)),
)


@lru_cache
def _font(name, size):
    return ImageFont.truetype(str(ASSETS / "fonts" / name), size)


@lru_cache
def _art(name):
    with Image.open(ASSETS / name) as image:
        return image.convert("RGB")


def make_card(seed: int, sample: Sample | None = None, *, demo=False):
    rng = random.Random(seed)
    sample = sample or SAMPLES[seed % len(SAMPLES)]
    if demo and sample == SAMPLES[0]:
        left, top, right, bottom = 33, 25, 25, 26
    else:
        left, right = rng.randint(17, 50), rng.randint(17, 50)
        top, bottom = rng.randint(21, 52), rng.randint(21, 52)
    x2, y2 = W - right, H - bottom
    ink = sample.ink
    face = Image.new("RGB", (W, H), (73, 76, 88))
    draw = ImageDraw.Draw(face)
    draw.rectangle((3, 3, W - 4, H - 4), outline=(104, 113, 132), width=1)
    draw.rectangle((7, 7, W - 8, H - 8), outline=(53, 59, 74), width=1)
    draw.rectangle((left, top, x2, y2), fill=(12, 16, 27))
    photo_box = (x2 - left - 2, y2 - top - 137)
    art = ImageOps.fit(_art(sample.art), photo_box, centering=(.52, .51))
    art = art.point(lambda value: int(value * .83))
    face.paste(art, (left + 1, top + 44))
    draw.rectangle((left, top, x2, y2), outline=ink, width=2)
    mono = "ibm-plex-mono.ttf"
    sans = "space-grotesk.ttf"
    draw.text((left + 13, top + 12), "O R B I T A L   A T L A S", font=_font(mono, 13), fill=(220, 223, 217))
    draw.text((x2 - 16, top + 12), sample.number, anchor="ra", font=_font(mono, 12), fill=ink)
    draw.line((left + 1, top + 42, x2 - 1, top + 42), fill=ink, width=1)
    draw.line((left + 1, y2 - 92, x2 - 1, y2 - 92), fill=ink, width=1)
    subtitle = "M51  /  SPIRAL GALAXY" if sample == SAMPLES[0] else "M16  /  EAGLE NEBULA"
    draw.text((left + 14, y2 - 82), subtitle, font=_font(mono, 12), fill=ink)
    draw.text((left + 12, y2 - 62), sample.title, font=_font(sans, 37), fill=(222, 223, 219))
    draw.text((left + 13, y2 - 16), "DEEP SKY SERIES", font=_font(mono, 8), fill=(179, 185, 194))
    draw.ellipse((x2 - 35, y2 - 43, x2 - 13, y2 - 21), outline=ink)
    draw.line((x2 - 24, y2 - 47, x2 - 24, y2 - 17), fill=ink)
    draw.line((x2 - 39, y2 - 32, x2 - 9, y2 - 32), fill=ink)
    ratio = (left / (left + right), top / (top + bottom))

    defects = []
    white = (251, 250, 243)
    for index, label in enumerate(CLASSES):
        if not demo and rng.random() < .22:
            continue
        if index == 0:
            x = 222 if demo else rng.randint(70, W - 155)
            y = 240 if demo else rng.randint(110, H - 180)
            length = 54 if demo else rng.randint(34, 75)
            points = [(x, y + 27), (x + length // 2, y + 16), (x + length, y)]
            draw.line(points, fill=white, width=3)
        elif index == 1:
            y = 340 if demo else rng.randint(100, H - 135)
            x = 1 if demo else rng.choice([1, W - 8])
            points = [(x, y), (x + 5, y + 11), (x + 3, y + 36), (x, y + 42)]
            draw.polygon(points, fill=white)
        else:
            points = [(2, 2), (18, 2), (9, 7), (5, 17), (2, 13)]
            if not demo and rng.random() < .5:
                points = [(W - 1 - x, H - 1 - y) for x, y in points]
            draw.polygon(points, fill=white)
        xs, ys = zip(*points)
        defects.append(Defect(label, max(0, min(xs) - 5), max(0, min(ys) - 5),
                              min(W, max(xs) + 6), min(H, max(ys) + 6)))
    array = cv2.cvtColor(np.asarray(face), cv2.COLOR_RGB2BGR)
    if not demo:
        factor = rng.uniform(.66, 1.04)
        array = np.clip(array * factor, 0, 255).astype(np.uint8)
    return array, defects, ratio


@lru_cache
def sample_scan(sample: Sample):
    card, _, _ = make_card(17 if sample == SAMPLES[0] else 31, sample, demo=True)
    rows, cols = 710, 584
    yy, xx = np.mgrid[:rows, :cols]
    ground = (19 + 9 * (1 - yy / rows) + 4 * xx / cols).astype(np.uint8)
    scan = np.stack([ground + 4, ground + 1, ground], axis=2)
    source = np.float32([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]])
    target = np.float32([[83, 55], [506, 67], [495, 650], [72, 644]])
    pose = cv2.getPerspectiveTransform(source, target)
    warped = cv2.warpPerspective(card, pose, (cols, rows))
    mask = cv2.warpPerspective(np.full((H, W), 255, np.uint8), pose, (cols, rows))
    scan[mask > 200] = warped[mask > 200]
    return scan
