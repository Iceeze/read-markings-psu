import csv
import hashlib
import io
import random
import re
from collections import defaultdict

from PIL import Image

from src.config import (
    CSV_SEPARATOR,
    DATA,
    DATASET,
    MMK,
    SEED,
    SPLITS,
    TEST_PERCENT,
    URAL,
    VALIDATION_PERCENT,
)

NAME = re.compile(
    r"Труба №(?P<pipe>[0-9]+) Плавка №(?P<year>[0-9]{4})-"
    r"(?P<heat>[^ ]+) Лист №(?P<sheet>[0-9]+)"
)
FIELDS = [
    "id",
    "path",
    "manufacturer",
    "pipe",
    "year",
    "heat",
    "sheet",
    "reference",
    "width",
    "height",
    "sha256",
    "duplicate_of",
]


def parse_name(stem: str) -> dict[str, str]:
    match = NAME.fullmatch(stem)
    if not match:
        raise ValueError("Неверное имя файла")

    fields = match.groupdict()
    heat, sheet = fields["heat"], fields["sheet"]
    if re.fullmatch(r"В[0-9]{6}", heat) and re.fullmatch(r"19[0-9]{7}", sheet):
        manufacturer = MMK
        reference = f"{sheet[:5]}-{sheet[5:]}"
    elif re.fullmatch(r"[ZV][0-9]{5}", heat) and len(sheet) <= 2:
        manufacturer = URAL
        reference = f"{heat}-{sheet}"
    else:
        raise ValueError("Неизвестный формат плавки или листа")

    return {**fields, "manufacturer": manufacturer, "reference": reference}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file, delimiter=CSV_SEPARATOR))


def save_csv(path, rows, fields):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(
        buffer, fieldnames=fields, delimiter=CSV_SEPARATOR, extrasaction="ignore"
    )
    writer.writeheader()
    writer.writerows(rows)
    content = buffer.getvalue().encode("utf-8-sig")
    if not path.exists():
        path.write_bytes(content)
    elif path.read_bytes() != content:
        raise ValueError(f"Данные изменились. Файл не перезаписан: {path}")


def labels():
    files = sorted(path for path in DATASET.rglob("*") if path.is_file())
    seen = {}
    rows = []
    for index, path in enumerate(files, start=1):
        relative = path.relative_to(DATASET).as_posix()
        try:
            fields = parse_name(path.stem)
            with path.open("rb") as file:
                digest = hashlib.file_digest(file, "sha256").hexdigest()
                file.seek(0)
                with Image.open(file) as image:
                    if image.format not in {"JPEG", "PNG"}:
                        raise ValueError("Неподдерживаемый формат")
                    image.load()
                    width, height = image.size
        except (ValueError, OSError, Image.DecompressionBombError) as error:
            print(f"{relative}: {error}")
            continue
        rows.append(
            dict(
                fields,
                id=str(index),
                path=relative,
                width=width,
                height=height,
                sha256=digest,
                duplicate_of=seen.get(digest),
            )
        )
        seen.setdefault(digest, index)
    if len(rows) != len(files):
        raise ValueError("Исправьте ошибки в dataset/ перед обучением")
    return rows


def take_groups(groups, target):
    selected, remaining = [], []
    for group in groups:
        if len(selected) + len(group) <= target:
            selected.extend(group)
        else:
            remaining.append(group)
    if len(selected) != target:
        raise ValueError("Невозможно набрать заданный размер без разделения групп")
    return selected, remaining


def split(rows):
    if not rows:
        raise ValueError("Пустая разметка")
    for field in ("path", "id"):
        if len({row[field] for row in rows}) != len(rows):
            raise ValueError(f"Повтор поля {field}")

    groups = defaultdict(lambda: defaultdict(list))
    hashes = {}
    for row in sorted(rows, key=lambda item: item["path"]):
        key = (row["year"], row["heat"], row["sheet"])
        owner = row["manufacturer"]
        if hashes.setdefault(row["sha256"], (owner, key)) != (owner, key):
            raise ValueError("Одинаковые фотографии с разной разметкой")
        groups[owner][key].append(row)

    rng = random.Random(SEED)
    parts = {"train": [], "validation": [], "test": []}
    for owner in sorted(groups):
        batches = list(groups[owner].values())
        rng.shuffle(batches)
        size = sum(map(len, batches))
        test_size = (size * TEST_PERCENT + 50) // 100
        val_size = ((size - test_size) * VALIDATION_PERCENT + 50) // 100
        test, rest = take_groups(batches, test_size)
        validation, train = take_groups(rest, val_size)
        parts["test"].extend(test)
        parts["validation"].extend(validation)
        for group in train:
            parts["train"].extend(group)
    return parts


def prepare_dataset():
    rows = labels()
    parts = split(rows)
    SPLITS.mkdir(parents=True, exist_ok=True)
    save_csv(DATA / "labels.csv", rows, FIELDS)
    for name, group in parts.items():
        fields = ["id", "path", "sha256"]
        if name != "test":
            fields += ["manufacturer", "reference"]
        save_csv(SPLITS / f"{name}.csv", group, fields)
        print(f"{name}: {len(group)}")
    return parts["train"]
