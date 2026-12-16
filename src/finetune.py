import os
from collections import defaultdict
from difflib import SequenceMatcher

import cv2
import numpy as np
import torch
from PIL import Image

from src.config import (
    BATCH_SIZE,
    CTC_EPOCHS,
    CTC_LR,
    DATA,
    DATASET,
    MMK,
    MODEL,
    MODELS,
    SEED,
    TORCH_THREADS,
)
from src.marking import align, enhance, locate, normalize
from src.prepare_dataset import read_csv
from src.tuned import prepare, tensor


def network():
    os.environ.setdefault("EASYOCR_MODULE_PATH", str(MODELS))
    import easyocr

    torch.set_num_threads(TORCH_THREADS)
    reader = easyocr.Reader(
        ["en"],
        gpu=False,
        detector=False,
        quantize=False,
        verbose=False,
    )
    return reader.recognizer, reader.converter


def augment(image, rng):
    h, w = image.shape
    matrix = cv2.getRotationMatrix2D(
        (w / 2, h / 2), rng.uniform(-1.3, 1.3), rng.uniform(0.94, 1.04)
    )
    matrix[:, 2] += rng.uniform(-2, 2, 2)
    image = cv2.warpAffine(image, matrix, (w, h), borderValue=255)
    image = cv2.GaussianBlur(image, (5, 5), rng.uniform(0.25, 1.15))
    return 255 - cv2.convertScaleAbs(255 - image, alpha=rng.uniform(0.72, 1.22))


@torch.no_grad()
def features(model, images):
    visual = model.FeatureExtraction(tensor(images))
    return visual.mean(2).transpose(1, 2).contiguous()


def training_features(pairs, model, converter, rng):
    """Вычисляем признаки VGG один раз для всех эпох."""
    rejected = {(r["id"], r["field"]) for r in read_csv(DATA / "rejected_fields.csv")}
    accepted = defaultdict(set)
    batches = []
    for name in ("mmk", "heat", "sheet"):
        group = [p for p in pairs if p[1] == name and (p[0], name) not in rejected]
        data = []
        for i in range(0, len(group), 32):
            part = group[i : i + 32]
            images = [prepare(p[3]) for p in part]
            x = features(model, images)
            with torch.no_grad():
                logits = model.Prediction(model.SequenceModeling(x))
            for (key, _, text, _), image, seq, output in zip(part, images, x, logits):
                ids = output.argmax(1).numpy()
                raw = converter.decode_greedy(ids, [len(ids)])[0]
                ratio = SequenceMatcher(None, text, raw.upper()).ratio()
                if name != "sheet" and ratio < 0.30:
                    continue
                if name == "sheet" and (image < 160).sum() < 90:
                    continue
                accepted[key].add(name)
                data.append((seq, text, augment(image, rng), augment(image, rng)))
        print(name, len(data), flush=True)
        for i in range(0, len(data), 16):
            chunk = data[i : i + 16]
            extra = features(model, [im for _, _, a, b in chunk for im in (a, b)])
            for j, (seq, text, _, _) in enumerate(chunk):
                batches.append((seq, text))
                batches.append((extra[2 * j], text))
                batches.append((extra[2 * j + 1], text))
    return batches, accepted


def finetune(rows):
    pairs, templates = training_data(rows)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model, converter = network()
    batches, accepted = training_features(pairs, model, converter, rng)
    head = torch.nn.Sequential(model.SequenceModeling, model.Prediction).train()
    optimizer = torch.optim.AdamW(head.parameters(), lr=CTC_LR)
    loss_fn = torch.nn.CTCLoss()
    groups = {}
    for x, label in batches:
        groups.setdefault(len(x), []).append(
            (x, [converter.character.index(c) for c in label])
        )
    for epoch in range(CTC_EPOCHS):
        chunks = []
        for group in groups.values():
            rng.shuffle(group)
            chunks.extend(
                group[i : i + BATCH_SIZE] for i in range(0, len(group), BATCH_SIZE)
            )
        rng.shuffle(chunks)
        for chunk in chunks:
            x = torch.stack([item[0] for item in chunk])
            y = torch.tensor([v for _, target in chunk for v in target])
            logits = head(x).log_softmax(2).transpose(0, 1)
            loss = loss_fn(
                logits, y, [len(logits)] * len(chunk), [len(t) for _, t in chunk]
            )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 5)
            optimizer.step()
        print(f"EasyOCR: {epoch + 1}/{CTC_EPOCHS}", flush=True)
    torch.save(
        {
            "head": head.state_dict(),
            "templates": {k: torch.from_numpy(v) for k, v in templates.items()},
        },
        MODEL,
    )
    return templates, accepted


def training_data(rows):
    def crop(row):
        with Image.open(DATASET / row["path"]) as image:
            return enhance(align(image)[0])

    sources = {r["id"]: r for r in rows}
    seeds = {
        "mmk": normalize(crop(sources["504"])[174:230, 29:349]),
        "ural": normalize(crop(sources["2030"])[202:258, 81:623]),
    }
    templates = {}
    pairs = []
    for kind, seed in seeds.items():
        group = [r for r in rows if (r["manufacturer"] == MMK) == (kind == "mmk")]
        examples = []
        for row in group[:110]:
            match = locate(crop(row), {kind: seed}, limit=1)[0]
            if match.score >= (0.49 if kind == "mmk" else 0.38):
                examples.append(normalize(match.strip))
        templates[kind] = np.mean(examples, axis=0).astype("uint8")
        for row in group:
            match = locate(crop(row), {kind: templates[kind]}, limit=1)[0]
            if match.score < (0.56 if kind == "mmk" else 0.50):
                continue
            fields = match.fields()
            if kind == "mmk":
                pairs.append((row["id"], kind, row["reference"], fields[0]))
            else:
                heat, sheet = row["reference"].split("-")
                pairs.append((row["id"], "heat", heat, fields[0]))
                pairs.append((row["id"], "sheet", sheet, fields[-1]))
    return pairs, templates
