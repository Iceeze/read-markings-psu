import re
from collections import Counter

import cv2
import numpy as np
import torch

from src.config import CTC_MIN_MATCH, MODEL
from src.marking import locate


def prepare(field):
    w = field.shape[1]
    kernel = (3, 3) if w == 320 else (3, 6)
    ink = cv2.erode(field, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, kernel))
    return cv2.resize(ink, (round(w * 0.8), 48), interpolation=cv2.INTER_AREA)


def tensor(images):
    return torch.from_numpy(np.stack(images)).float()[:, None] / 127.5 - 1


def normalize_number(kind, text):
    if kind == "mmk":
        digits = text.replace("-", "")
        if re.fullmatch(r"9[0-3]\d0[0-3]00[012]", digits):
            digits = "1" + digits
        if re.fullmatch(r"19[0-3]\d0[0-3]00[012]", digits):
            return digits[:5] + "-" + digits[5:]
    else:
        found = re.search(r"[VZ][23]\d{4}-\d{1,2}$", text)
        if found:
            return found.group()
    return None


class TunedReader:
    def __init__(self):
        import easyocr

        state = torch.load(MODEL, map_location="cpu", weights_only=True)
        self.templates = {name: t.numpy() for name, t in state["templates"].items()}
        reader = easyocr.Reader(
            ["en"],
            gpu=False,
            detector=False,
            quantize=False,
            verbose=False,
            download_enabled=False,
        )
        self.model = reader.recognizer
        self.converter = reader.converter
        head = torch.nn.Sequential(self.model.SequenceModeling, self.model.Prediction)
        head.load_state_dict(state["head"])
        self.model.eval()

    @torch.inference_mode()
    def read(self, field):
        image = prepare(field)
        views = [image, 255 - cv2.convertScaleAbs(255 - image, alpha=1.75)]

        for dx in (-2, 2):
            matrix = cv2.getRotationMatrix2D((image.shape[1] / 2, 24), 0, 1.05)
            matrix[0, 2] += dx
            views.append(
                cv2.warpAffine(image, matrix, (image.shape[1], 48), borderValue=255)
            )

        outputs = self.model(tensor(views), None)
        options = []

        for logits in outputs:
            probs, ids = logits.softmax(1).max(1)
            raw = self.converter.decode_greedy(ids.numpy(), [len(ids)])[0]
            confidence = float(probs[ids != 0].mean()) if raw else 0
            options.append((raw, confidence))

        return options

    def best(self, image):
        matches = locate(image, self.templates, limit=3)
        candidates = []

        for match in matches:
            if match.score < CTC_MIN_MATCH[match.kind]:
                continue

            parts = match.fields()
            options = self.read(parts[0])
            sheets = self.read(parts[-1]) if match.kind == "ural" else None
            local = []

            for index, (text, confidence) in enumerate(options):
                if sheets:
                    sheet, other = sheets[index]
                    text += "-" + sheet
                    confidence = min(confidence, other)

                number = normalize_number(match.kind, text)
                if number:
                    score = match.score + 0.4 * confidence
                    local.append((score, number))

            votes = Counter(number for _, number in local)

            for score, number in local:
                candidates.append((score + 0.04 * votes[number], match, number))

        return max(candidates, key=lambda c: c[0], default=None)
