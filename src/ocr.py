import os

import cv2
import numpy as np
import torch

from src.config import (
    CRAFT_CANVAS,
    DIGITS,
    HEAT_PATTERN,
    MMK_PATTERN,
    MODELS,
    OPENCV_THREADS,
    TORCH_THREADS,
)
from src.marking import enhance


def dot_rows(binary):
    """Ищем две строки точечной печати по горизонтальным рядам точек."""

    stats = cv2.connectedComponentsWithStats((binary < 165).astype("uint8"))[2][1:]
    _, y, w, h, area = stats.T
    dots = (area >= 5) & (area < 125) & (h < 10) & (w < 17)
    ys = (y + h // 2)[dots]
    hist = np.bincount(ys, minlength=len(binary))
    peaks = np.flatnonzero(
        (hist >= 4) & (hist >= np.roll(hist, 1)) & (hist > np.roll(hist, -1))
    )
    if len(peaks) < 4:
        return []

    groups = np.split(peaks, np.flatnonzero(np.diff(peaks) > 12) + 1)

    return [
        (int(g[0]), int(g[-1]))
        for g in groups
        if len(g) >= 3 and 10 <= g[-1] - g[0] <= 75 and hist[g].sum() >= 16
    ]


def fields(binary, top, bottom):
    """Отделяем группы символов по широким пробелам внутри строки."""

    margin = max(10, (bottom - top) // 3)
    line = binary[max(0, top - margin) : bottom + margin + 1]
    active = np.flatnonzero((line < 150).sum(axis=0) >= 3)
    if not len(active):
        return []

    gaps = np.flatnonzero(np.diff(active) > max(14, (bottom - top) * 0.63))
    spans = np.split(active, gaps + 1)

    return [
        line[:, max(0, g[0] - 5) : g[-1] + 6]
        for g in spans
        if len(g) >= 8 and (line[:, g] < 150).sum() >= 60
    ]


def mmk_regions(binary, boxes):
    h = len(binary)
    regions = []

    for x1, x2, y1, y2 in boxes:
        ratio = (x2 - x1) / max(1, y2 - y1)
        if 2.6 < ratio < 7.8 and x2 - x1 > 85:
            regions.append(binary[max(0, y1) : y2, max(0, x1) : x2])

    if not regions:
        regions = [
            binary[h // 4 : 3 * h // 4, :],
            binary[h // 2 :, :],
            binary[: h // 2, :],
        ]

    return regions[:6]


class OCR:
    def __init__(self):
        os.environ.setdefault("EASYOCR_MODULE_PATH", str(MODELS))
        import easyocr

        torch.set_num_threads(TORCH_THREADS)
        cv2.setNumThreads(OPENCV_THREADS)
        self.ocr = easyocr.Reader(["en"], gpu=False, verbose=False)
        self.alphabet = self.ocr.converter.character

    @torch.inference_mode()
    def read(self, region, pattern):
        """Выбираем пики CTC по порядку, ограничивая алфавит каждой позиции."""

        width = max(96, min(896, round(64 * region.shape[1] / region.shape[0])))
        line = cv2.resize(region, (width, 64), interpolation=cv2.INTER_CUBIC)
        tensor = torch.from_numpy(line).float()[None, None] / 127.5 - 1
        logits = self.ocr.recognizer(tensor, None)[0].log_softmax(1).numpy()
        raw = self.ocr.converter.decode_greedy(logits.argmax(1), [len(logits)])[0]
        path = []
        score = np.zeros(len(logits))

        for chars in pattern:
            ids = np.array([self.alphabet.index(c) for c in chars])
            values = logits[:, ids]
            best = values.argmax(1)
            evidence = values.max(1) - np.maximum(logits[:, 0], -4)
            total = score + evidence
            previous = np.maximum.accumulate(total)
            choices = np.maximum.accumulate(
                np.where(total == previous, np.arange(len(total)), -1)
            )

            path.append((choices, ids[best]))
            score = np.r_[-np.inf, -np.inf, previous[:-2]]

        pos = len(logits) - 1
        result = []

        for choices, letters in reversed(path):
            peak = choices[pos]
            result.append(self.alphabet[letters[peak]])
            pos = peak - 2

        text = "".join(reversed(result))
        return text, float(previous[-1] / len(pattern)), raw

    def mmk(self, binary, boxes):
        candidates = []
        for region in mmk_regions(binary, boxes):
            for flip in (False, True):
                line = cv2.flip(region, -1) if flip else region
                text, score, raw = self.read(line, MMK_PATTERN)
                score -= abs(len(raw.replace("-", "")) - 9) * 0.45

                if raw.startswith("19"):
                    score += 1

                if len(raw) > 5 and raw[5] == "-":
                    score += 0.6

                candidates.append((score, text[:5] + "-" + text[5:]))

        return max(candidates)

    def ural(self, binary, rows):
        candidates = []
        for flip in (False, True):
            top, bottom = rows[-1 if flip else 0]
            line = binary

            if flip:
                top, bottom = len(binary) - 1 - bottom, len(binary) - 1 - top
                line = cv2.flip(binary, -1)

            if len(rows) == 2:
                step = (sum(rows[1]) - sum(rows[0])) / 2
                if 32 <= step <= 100:
                    mid = (top + bottom) // 2
                    top, bottom = mid - int(step * 0.34), mid + int(step * 0.34)

            parts = fields(line, top, bottom)
            if len(parts) < 3:
                continue

            heat, lot, sheet = parts[-3:]
            if sheet.shape[1] > 2.0 * sheet.shape[0] or lot.shape[1] < lot.shape[0]:
                continue

            heat = heat[:, -int(lot.shape[1] * 1.62) :]
            number, s1, r1 = self.read(heat, HEAT_PATTERN)
            batch, s2, r2 = self.read(lot, [DIGITS] * 4)
            length = 1 if sheet.shape[1] / sheet.shape[0] < 0.82 else 2
            leaf, s3, _ = self.read(sheet, [DIGITS] * length)
            score = (s1 * 6 + s2 * 4 + s3 * length) / (10 + length)
            score -= abs(len(r1) - 6) * 0.3 + abs(len(r2) - 4) * 0.3
            candidates.append((score, f"{number}-{batch}-{leaf}"))
        return max(candidates, default=None)

    def read_batch(self, lot):
        ink = cv2.erode(lot, np.ones((5, 3), np.uint8))
        return self.read(ink, [DIGITS] * 4)[:2]

    def fallback(self, crop, binary, located, rows):
        ink = cv2.erode(binary, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 5)))
        boxes = self.ocr.detect(
            ink,
            canvas_size=CRAFT_CANVAS,
            text_threshold=0.45,
            low_text=0.28,
            width_ths=0.55,
        )[0][0]
        best = None

        if rows and (len(rows) == 2 or len(boxes) < 4):
            best = self.ural(ink, rows)

        is_ural = best is not None and best[0] > -1.6
        if not is_ural:
            best = self.mmk(binary, boxes)

        if best[0] < 0 or not located or not boxes:
            contrast = cv2.createCLAHE(clipLimit=2.0).apply(crop)
            other = cv2.erode(enhance(contrast), np.ones((3, 3), np.uint8))
            second = self.ural(other, rows) if is_ural else self.mmk(other, boxes)

            if second and second[0] > best[0]:
                best = second

        return best[1]
