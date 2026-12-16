import cv2
import numpy as np
import torch
from torch import nn

CHARS = "0123456789VZ- "


def network():
    layers = []
    channels = 1
    for width, stride in [(16, 2), (32, 2), (48, (2, 1)), (64, 1)]:
        layers.extend(
            [
                nn.Conv2d(channels, width, 3, stride, padding=1, bias=False),
                nn.BatchNorm2d(width),
                nn.ReLU(),
            ]
        )
        channels = width
    layers.extend(
        [
            nn.Conv2d(64, 96, (3, 5), stride=(1, 3), padding=(0, 1)),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Conv2d(96, len(CHARS), 1),
        ]
    )
    return nn.Sequential(*layers)


def center_sheet(image):
    ink = cv2.dilate(image, np.ones((4, 2), np.uint8))
    mass = ink[6:50].astype(float).sum(0)
    active = np.flatnonzero(mass > max(180, mass.max() * 0.24))
    if not len(active):
        return image[:, 15:75]

    spans = np.split(active, np.flatnonzero(np.diff(active) > 20) + 1)
    group = max(spans, key=lambda g: mass[g].sum())
    size = group[-1] - group[0] + 1
    center = (group[0] + group[-1]) / 2
    if size < 36:
        center -= 15
    source = cv2.copyMakeBorder(image, 0, 0, 40, 40, cv2.BORDER_CONSTANT, value=0)

    return cv2.getRectSubPix(source, (60, 56), (float(center + 40), 27.5))


def fields(strip, kind):
    ink = 255 - strip

    if kind == "mmk":
        pieces = [(ink, 10)]
    else:
        pieces = [(ink[:, 11:185], 6), (center_sheet(ink[:, 405:]), 2)]

    out = []

    for piece, count in pieces:
        if kind == "ural":
            piece = cv2.dilate(piece, np.ones((4, 2), np.uint8))
        line = cv2.resize(piece, (count * 12, 24), interpolation=cv2.INTER_AREA)
        out.append(
            cv2.convertScaleAbs(line, alpha=220 / max(40, np.percentile(line, 96)))
        )

    return np.hstack(out)


def tensor(images):
    return torch.from_numpy(np.stack(images)).float()[:, None] / 255
