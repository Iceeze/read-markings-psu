import csv
import re
from math import sqrt
from time import perf_counter

import cv2

from src.config import CSV_SEPARATOR, DATA, DATASET, MMK, REPORT, SPLITS, URAL
from src.marking import load_pixels
from src.prepare_dataset import read_csv
from src.reader import Reader

FIELDS = [
    "type",
    "manufacturer",
    "total",
    "hits",
    "accuracy_pct",
    "ci95_low_pct",
    "ci95_high_pct",
    "mean_seconds",
    "max_seconds",
    "over_10s",
    "errors",
    "source_files",
    "prepared",
    "train",
    "validation",
    "id",
    "path",
    "reference",
    "prediction",
    "correct",
    "valid_format",
    "method",
    "seconds",
    "error",
]


def recognize(reader, row):
    start = perf_counter()
    try:
        prediction, method = reader.recognize(load_pixels(DATASET / row["path"]))
        error = ""
    except (OSError, ValueError, RuntimeError, cv2.error) as exc:
        prediction = method = ""
        error = str(exc) or type(exc).__name__
    return {
        "type": "photo",
        "id": row["id"],
        "path": row["path"],
        "prediction": prediction,
        "method": method,
        "seconds": perf_counter() - start,
        "error": error,
    }


def score(photo, label):
    manufacturer = label["manufacturer"]
    reference = label["reference"]
    answer = photo["prediction"]
    if manufacturer == URAL:
        match = re.fullmatch(r"([VZ]\d{5})-\d{4}-(\d{1,2})", answer)
        if match:
            answer = "-".join(match.groups())
    else:
        match = re.fullmatch(r"\d{5}-\d{4}", answer)
    photo.update(
        manufacturer=manufacturer,
        reference=reference,
        valid_format=bool(match),
        correct=bool(match) and answer == reference,
    )


def summary(name, photos):
    n = len(photos)
    result = {"type": "summary", "manufacturer": name, "total": n}
    if not n:
        return result
    hits = sum(p["correct"] for p in photos)
    times = [p["seconds"] for p in photos]
    rate = hits / n
    z = 1.96
    center = (hits + z * z / 2) / (n + z * z)
    margin = z * sqrt(hits * (1 - rate) + z * z / 4) / (n + z * z)
    return dict(
        result,
        hits=hits,
        accuracy_pct=round(100 * rate, 2),
        ci95_low_pct=round(100 * (center - margin), 2),
        ci95_high_pct=round(100 * (center + margin), 2),
        mean_seconds=round(sum(times) / n, 3),
        max_seconds=round(max(times), 3),
        over_10s=sum(t > 10 for t in times),
        errors=sum(bool(p["error"]) for p in photos),
    )


def save_report(photos):
    labels = {row["id"]: row for row in read_csv(DATA / "labels.csv")}
    for photo in photos:
        label = labels[photo["id"]]
        if label["path"] != photo["path"]:
            raise ValueError(f"Фото не совпадает с разметкой: {photo['path']}")
        score(photo, label)
    total = summary("Все", photos)
    total.update(
        source_files=sum(p.is_file() for p in DATASET.rglob("*")),
        prepared=len(labels),
        train=len(read_csv(SPLITS / "train.csv")),
        validation=len(read_csv(SPLITS / "validation.csv")),
    )
    REPORT.parent.mkdir(exist_ok=True)
    temp = REPORT.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS, delimiter=CSV_SEPARATOR)
        writer.writeheader()
        writer.writerow(total)
        for name in (MMK, URAL, "Северсталь"):
            writer.writerow(
                summary(name, [p for p in photos if p["manufacturer"] == name])
            )
        writer.writerows(photos)
    temp.replace(REPORT)
    print(f"{total['hits']} из {len(photos)} ({total['accuracy_pct']}%)")


if __name__ == "__main__":
    test = read_csv(SPLITS / "test.csv")
    if not test or len({p["id"] for p in test}) != len(test):
        raise ValueError("Пустая тестовая выборка или повтор ID")
    reader = Reader()
    save_report([recognize(reader, row) for row in test])
