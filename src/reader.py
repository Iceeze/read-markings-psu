import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from src.config import (
    CANDIDATES,
    DIGITS,
    DOT_MIN_SCORE,
    DOT_SCALES,
    HEAT_BONUS,
    HEAT_PATTERN,
    MIN_MATCH,
    MIN_SCORE,
    MMK_PATTERN,
    SHEET_CONFIDENCE,
    WEIGHTS,
)
from src.digits import CHARS, fields, network, tensor
from src.marking import align, enhance, load_pixels, locate, rotated
from src.ocr import OCR, dot_rows
from src.tuned import TunedReader

PATTERNS = {
    "mmk": MMK_PATTERN[:5] + ["-"] + MMK_PATTERN[5:],
    "ural": HEAT_PATTERN + [DIGITS + " ", DIGITS],
}


def mask(pattern):
    return np.array(
        [[0 if c in allowed else -100 for c in CHARS] for allowed in pattern]
    )


def choose_heat(logits, known):
    scores = logits[np.arange(6), known].sum(1)
    if scores.max() + HEAT_BONUS > logits.max(1).sum():
        ids = known[scores.argmax()]
    else:
        ids = logits.argmax(1)
    return "".join(CHARS[i] for i in ids)


class Reader:
    def __init__(self):
        self.ocr = OCR()
        self.tuned = TunedReader()
        state = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
        self.nets = []
        for weights in state["nets"]:
            model = network()
            model.load_state_dict(weights)
            self.nets.append(model.eval())
        self.known = np.array(
            [[CHARS.index(c) for c in heat] for heat in state["heats"]]
        )

    @torch.inference_mode()
    def find(self, image, thresholds=MIN_SCORE):
        templates = {kind: self.tuned.templates[kind] for kind in thresholds}
        matches = locate(image, templates, limit=CANDIDATES)
        candidates = []
        for kind, threshold in thresholds.items():
            group = [
                m for m in matches if m.kind == kind and m.score >= MIN_MATCH[kind]
            ]
            if not group:
                continue
            batch = tensor([fields(m.strip, kind) for m in group])
            outputs = sum(model(batch) for model in self.nets) / len(self.nets)
            for match, logits in zip(group, outputs.squeeze(2).transpose(1, 2)):
                probs = (logits / 2).log_softmax(1).numpy() + mask(PATTERNS[kind])
                score = match.score + 0.42 * probs.max(1).mean()
                if score >= threshold:
                    candidates.append((score, match, logits.numpy(), probs))
        return max(candidates, key=lambda item: item[0], default=None)

    def decode(self, candidate, batch=None):
        _, match, out, probs = candidate
        text = "".join(CHARS[i] for i in probs.argmax(1))

        if match.kind == "mmk":
            if text[6] == "2" and out[9, :3].max() - out[9, 0] < 1.4:
                text = text[:9] + "0"
        else:
            heat = choose_heat(out[:6] + mask(PATTERNS["ural"][:6]), self.known)
            sheet = text[6:].strip()
            _, lot, leaf = match.fields()

            if probs[6:].max(1).min() < np.log(SHEET_CONFIDENCE):
                votes = {value for value, _ in self.tuned.read(leaf)}

                if len(votes) == 1:
                    value = votes.pop()
                    if value.isdigit() and len(value) <= 2:
                        sheet = value

            if batch is None:
                batch, _ = self.ocr.read_batch(lot)

            text = f"{heat}-{batch}-{sheet}"

        return text

    def read_dotted(self, ink):
        """Для обрезанной плавки выбираем масштаб по читаемости партии."""

        wide = cv2.copyMakeBorder(ink, 55, 55, 220, 220, cv2.BORDER_CONSTANT, value=255)
        options = []

        for scale in DOT_SCALES:
            small = cv2.resize(wide, None, fx=scale, fy=scale)
            candidate = self.find(small, DOT_MIN_SCORE)
            if candidate:
                _, match, _, _ = candidate
                _, lot, _ = match.fields()
                batch, score = self.ocr.read_batch(lot)

                if score > 0:
                    options.append((score, candidate, batch))

        if not options:
            return None

        _, candidate, batch = max(options, key=lambda x: x[0])

        return self.decode(candidate, batch)

    def recognize(self, image):
        """Возвращает номер и способ, которым прочитана строка."""

        crop, angle, located = align(image)
        ink = enhance(crop)

        if located:
            best = self.find(ink)

            if not best:
                best = self.find(rotated(image, angle + 90))

            if not best:
                padded = cv2.copyMakeBorder(
                    ink, 55, 55, 110, 110, cv2.BORDER_CONSTANT, value=255
                )
                attempts = [
                    self.find(cv2.resize(padded, None, fx=1, fy=scale))
                    for scale in (0.86, 1.0, 1.16)
                ]
                best = max(
                    filter(None, attempts), key=lambda item: item[0], default=None
                )

            if best:
                return self.decode(best), "digits"

            candidate = self.tuned.best(ink)
            if candidate:
                _, match, number = candidate
                if match.kind == "ural":
                    heat, sheet = number.split("-")
                    batch, _ = self.ocr.read_batch(match.fields()[1])
                    number = f"{heat}-{batch}-{sheet}"

                return number, "ctc"

        rows = dot_rows(ink)
        if len(rows) == 2:
            number = self.read_dotted(ink)
            if number:
                return number, "digits"

        return self.ocr.fallback(crop, ink, located, rows), "craft"

    def __call__(self, image):
        return self.recognize(image)[0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("photo", type=Path)
    args = parser.parse_args()
    reader = Reader()
    print(reader(load_pixels(args.photo)))
