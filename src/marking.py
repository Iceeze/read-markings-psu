from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from src.config import IMAGE_SIZE


def align(image: Image.Image):
    gray = np.asarray(image.convert("L"))
    scale = IMAGE_SIZE / max(gray.shape)
    gray = cv2.resize(
        gray,
        (max(1, round(gray.shape[1] * scale)), max(1, round(gray.shape[0] * scale))),
    )
    if min(gray.shape) < 64:
        gray = cv2.copyMakeBorder(gray, 32, 32, 32, 32, cv2.BORDER_REPLICATE)

    detail = cv2.subtract(gray, cv2.GaussianBlur(gray, (23, 23), 5))
    threshold = max(10, int(np.percentile(detail, 99.5) * 0.45))
    stats = cv2.connectedComponentsWithStats((detail > threshold).astype("uint8"))[2]
    h, w = gray.shape
    mask = np.zeros_like(gray)
    for x, y, width, height, area in stats:
        if not (4 <= area <= 450 and 2 <= width <= 38 and 2 <= height <= 38):
            continue
        if (x < 140 and y < 62) or (x < 320 and y > h - 63):
            continue
        mask[y : y + height, x : x + width] = 1

    ys, xs = np.nonzero(mask * (detail > threshold))
    if len(xs) < 40:
        return gray, 0.0, False

    step = max(1, len(xs) // 5000)
    x = xs[::step] - w / 2
    y = ys[::step] - h / 2

    def score(angle):
        t = np.deg2rad(angle)
        bins = ((y * np.cos(t) - x * np.sin(t) + 1100) / 3).astype(int)
        counts = np.bincount(bins)
        return counts @ counts

    angle = max(range(-90, 90, 2), key=score)
    angle = max(np.arange(angle - 2, angle + 2.1, 0.25), key=score)
    transform = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
    u, v = transform @ np.array([xs, ys, np.ones_like(xs)])
    hist = np.bincount((v + 1100).astype(int))
    center = np.convolve(hist, np.ones(190), mode="same").argmax() - 1100
    selected = abs(v - center) < 205
    left, right = np.percentile(u[selected], [1, 99])
    top, bottom = np.percentile(v[selected], [1, 99])
    transform[:, 2] += [35 - left, 30 - top]
    size = (int(right - left + 70), int(bottom - top + 60))
    crop = cv2.warpAffine(gray, transform, size, borderValue=int(np.median(gray)))

    return crop, float(angle), True


def enhance(crop):
    background = cv2.GaussianBlur(crop, (35, 35), 8)
    contrast = cv2.subtract(crop, background)
    gain = min(9, 215 / max(1, np.percentile(contrast, 99.6)))
    return 255 - cv2.convertScaleAbs(contrast, alpha=float(gain))


def load_pixels(file, formats=None):
    with Image.open(file, formats=formats) as source:
        pixels = source.convert("RGB")
    pixels.info.clear()
    return pixels


def rotated(image, angle):
    gray = np.array(image.convert("L"))
    h, w = gray.shape
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, IMAGE_SIZE / max(w, h))
    matrix[:, 2] += [750 - w / 2, 750 - h / 2]
    return enhance(
        cv2.warpAffine(gray, matrix, (1500, 1500), borderMode=cv2.BORDER_REPLICATE)
    )


@dataclass
class Match:
    score: float
    kind: str
    strip: np.ndarray

    def fields(self):
        if self.kind == "mmk":
            return [self.strip]
        return [self.strip[:, :198], self.strip[:, 226:370], self.strip[:, 411:]]


def normalize(image):
    ink = cv2.GaussianBlur(255 - image, (5, 5), 1.2)
    return cv2.addWeighted(ink, 1, cv2.blur(ink, (37, 1)), -0.55, 0)


def locate(image, templates, limit):
    ink = normalize(image)
    small = cv2.resize(ink, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    best = []

    for kind, ref in templates.items():
        h, w = ref.shape
        peaks = []

        for width in range(round(w * 0.15), round(w * 0.30), max(2, round(w * 0.006))):
            height = round(width * h / w)
            if height > len(small) or width > small.shape[1]:
                continue

            template = cv2.resize(ref, (width, height), interpolation=cv2.INTER_AREA)

            for flip in (False, True):
                kernel = cv2.flip(template, -1) if flip else template
                scores = cv2.matchTemplate(small, kernel, cv2.TM_CCOEFF_NORMED)

                for _ in range(limit):
                    _, score, _, (x, y) = cv2.minMaxLoc(scores)
                    if score < 0:
                        break

                    peaks.append((score, x, y, width, height, flip))
                    scores[
                        max(0, y - height // 2) : y + height // 2 + 1,
                        max(0, x - width // 3) : x + width // 3 + 1,
                    ] = -1

        selected = []

        for peak, x, y, width, height, flip in sorted(peaks, key=lambda item: -item[0]):
            if any(
                abs(x - u) < width * 0.28 and abs(y - v) < height * 0.55 and flip == f
                for u, v, f in selected
            ):
                continue

            selected.append((x, y, flip))
            source = image[4 * y : 4 * (y + height), 4 * x : 4 * (x + width)]
            strip = cv2.resize(source, (w, h))
            if flip:
                strip = cv2.flip(strip, -1)

            best.append(Match(peak, kind, strip))

            if len(selected) == limit:
                break

    return sorted(best, key=lambda m: m.score, reverse=True)
