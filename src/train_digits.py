import random

import cv2
import torch
from PIL import Image

from src.config import (
    BATCH_SIZE,
    CANDIDATES,
    CNN_THREADS,
    DATA,
    DATASET,
    DIGIT_EPOCHS,
    DIGIT_LR,
    MMK,
    SEED,
    URAL,
    WEIGHTS,
)
from src.digits import CHARS, fields, network, tensor
from src.marking import align, enhance, locate
from src.prepare_dataset import read_csv


def samples(rows, templates, approved):
    extra = {p["id"]: int(p["rank"]) for p in read_csv(DATA / "extra_strips.csv")}
    if not (approved.keys() | extra.keys()) <= {r["id"] for r in rows}:
        raise ValueError("Разметка содержит ID вне train")
    for row in rows:
        key = row["id"]
        if key not in approved and key not in extra:
            continue
        kind = "mmk" if row["manufacturer"] == MMK else "ural"
        with Image.open(DATASET / row["path"]) as image:
            crop = enhance(align(image)[0])
        candidates = locate(crop, {kind: templates[kind]}, limit=CANDIDATES)
        strip = candidates[extra.get(key, 0)].strip
        text = row["reference"]
        if kind == "ural":
            heat, sheet = text.split("-")
            text = heat + sheet.rjust(2)
        target = [CHARS.index(c) for c in text]
        if kind == "ural" and key in approved:
            if "heat" not in approved[key]:
                target[:6] = [-100] * 6
            if "sheet" not in approved[key]:
                target[6:] = [-100] * 2
        yield kind, fields(strip, kind), target, key in extra


def fit(samples, seed, angle, shear, expanded):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    data = {"mmk": [], "ural": []}
    for kind, x, y, extra in samples:
        if expanded or not extra:
            data[kind].append((x, y))
    net = network()
    opt = torch.optim.AdamW(net.parameters(), lr=DIGIT_LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, DIGIT_EPOCHS, eta_min=0.0002
    )
    for epoch in range(DIGIT_EPOCHS):
        batches = []
        for group in data.values():
            rng.shuffle(group)
            batches.extend(
                group[i : i + BATCH_SIZE] for i in range(0, len(group), BATCH_SIZE)
            )
        rng.shuffle(batches)
        for batch in batches:
            images = []
            for im, _ in batch:
                h, w = im.shape
                mat = cv2.getRotationMatrix2D(
                    (w / 2, h / 2), rng.uniform(-angle, angle), 1
                )
                mat[0, 1] += rng.uniform(-shear, shear)
                mat[:, 2] += [
                    rng.uniform(-1.3, 1.3) - 12 * mat[0, 1],
                    rng.uniform(-1.7, 1.7),
                ]
                im = cv2.warpAffine(im, mat, (w, h))
                images.append(cv2.convertScaleAbs(im, alpha=rng.uniform(0.72, 1.35)))
            target = torch.tensor([y for _, y in batch])
            out = net(tensor(images)).squeeze(2)
            loss = torch.nn.functional.cross_entropy(out, target)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        if (epoch + 1) % 4 == 0:
            print(f"CNN: {epoch + 1}/{DIGIT_EPOCHS}", flush=True)
    return net.state_dict()


def train_digits(rows, templates, approved):
    torch.set_num_threads(CNN_THREADS)
    images = list(samples(rows, templates, approved))
    weights = [fit(images, SEED, 1.35, 0.09, False), fit(images, 91, 1.8, 0.13, True)]
    heats = sorted(
        {r["reference"].split("-")[0] for r in rows if r["manufacturer"] == URAL}
    )
    torch.save({"nets": weights, "heats": heats}, WEIGHTS)
