import math
import random
from collections import defaultdict
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageOps
from torch import Tensor
from torch.utils.data import Dataset
from torchvision.transforms import functional as vision

from registry import DEVELOPMENT, FIELDS, LEVELS, Lesion

STRESS = ("clean", "blur", "low_light", "rotation", "compression", "missing", "phone")
DIMENSIONS = tuple(len(LEVELS[k]) if k in LEVELS else 1 for k in FIELDS)
INPUT = sum(DIMENSIONS)


def encode(answers: Sequence[str]) -> Tensor:
    if len(answers) != len(FIELDS) or not all(answers):
        raise ValueError("incomplete history")
    values: list[float] = []
    for key, value in zip(FIELDS, answers, strict=True):
        if key == "age":
            values.append(float(value) / 100)
        elif key == "duration":
            values.append(math.log1p(float(value)) / math.log(366))
        else:
            levels = LEVELS[key]
            if value not in levels:
                raise ValueError("invalid level")
            values.extend(float(level == value) for level in levels)
    return torch.tensor(values, dtype=torch.float32)


def photograph(path: Path, side: int, stress: str = "clean") -> Tensor:
    with Image.open(path) as raw:
        rgb = ImageOps.exif_transpose(raw).convert("RGB")
    frame = ImageOps.pad(rgb, (side, side), method=Image.Resampling.BILINEAR)
    if stress == "low_light":
        frame = ImageEnhance.Brightness(frame).enhance(0.4)
    elif stress == "rotation":
        frame = frame.rotate(15, resample=Image.Resampling.BILINEAR)
    elif stress == "compression":
        with BytesIO() as data:
            frame.save(data, format="JPEG", quality=12)
            data.seek(0)
            with Image.open(data) as compressed:
                frame = compressed.convert("RGB")
    elif stress not in STRESS:
        raise ValueError("unknown perturbation")
    tensor: Tensor = vision.to_tensor(frame)
    if stress == "blur":
        padded = torch.nn.functional.pad(tensor, (4, 4, 0, 0), mode="reflect")
        tensor = padded.unfold(-1, 9, 1).mean(-1)
    return tensor.sub(0.5).div(0.5)


def augment(photo: Tensor, rng: random.Random) -> Tensor:
    side = photo.size(-1)
    length = rng.randint(round(side * 0.75), side)
    start = rng.randint(0, side - length)
    left = rng.randint(0, side - length)
    view: Tensor = vision.resized_crop(
        photo, start, left, length, length, [side, side], antialias=True
    )
    if rng.random() < 0.5:
        view = vision.hflip(view)
    view = view.mul(rng.uniform(0.8, 1.2)).add(rng.uniform(-0.12, 0.12))
    if rng.random() < 0.2:
        view = vision.rgb_to_grayscale(view, num_output_channels=3)
    return view.clamp(-1, 1)


class Views(Dataset[tuple[Tensor, Tensor]]):
    def __init__(self, items: Sequence[Lesion], side: int, seed: int) -> None:
        self.items = [
            x
            for x in items
            if x.quality and x.site in DEVELOPMENT and x.role == "unlabelled"
        ]
        self.side = side
        self.seed = seed
        if len(self.items) < 2:
            raise ValueError("insufficient unlabelled development images")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        photo = photograph(self.items[index].image_path(), self.side)
        rng = random.Random(f"{self.seed}-{index}")
        return augment(photo, rng), augment(photo, rng)


@dataclass(frozen=True)
class Batch:
    image: Tensor
    history: Tensor
    target: Tensor

    def to(self, device: torch.device) -> "Batch":
        return Batch(
            self.image.to(device), self.history.to(device), self.target.to(device)
        )

    def __len__(self) -> int:
        return len(self.target)


def collate(items: Sequence[Lesion], side: int, stress: str = "clean") -> Batch:
    if not items or not all(x.trainable for x in items):
        raise ValueError("invalid binary batch")
    if stress == "missing":
        raise ValueError("missing history excluded from alignment")
    if items[0].embedding is not None:
        if stress not in ("clean", "phone"):
            raise ValueError("image stress requires pixels")
        vectors = [x.embedding for x in items if x.embedding is not None]
        if len(vectors) != len(items):
            raise ValueError("mixed visual modalities")
        images = torch.from_numpy(np.stack(vectors))
    else:
        images = torch.stack([photograph(x.image_path(), side, stress) for x in items])
    histories = torch.stack([encode(x.answers) for x in items])
    target = torch.tensor([x.label for x in items], dtype=torch.long)
    return Batch(images, histories, target)


def chunks(items: Sequence[Lesion], size: int) -> Iterator[Sequence[Lesion]]:
    if size < 1:
        raise ValueError("batch size")
    for begin in range(0, len(items), size):
        yield items[begin : begin + size]


class Balance:
    def __init__(self, items: Sequence[Lesion]) -> None:
        self.groups: dict[int, dict[str, list[Lesion]]] = {
            0: defaultdict(list),
            1: defaultdict(list),
        }
        owners: dict[str, int] = {}
        for item in items:
            if not item.trainable:
                continue
            if owners.setdefault(item.patient, item.label) != item.label:
                raise ValueError("mixed patient labels in sampling frame")
            self.groups[item.label][item.patient].append(item)

    @property
    def capacity(self) -> int:
        return min(len(group) for group in self.groups.values())

    def draw(self, n: int, rng: random.Random) -> list[Lesion]:
        if not 0 <= n <= self.capacity:
            raise ValueError("insufficient distinct patients per class")
        selected: list[Lesion] = []
        for group in self.groups.values():
            keys = sorted(group)
            rng.shuffle(keys)
            for key in keys[:n]:
                selected.append(rng.choice(group[key]))
        rng.shuffle(selected)
        return selected


@dataclass(frozen=True)
class Episode:
    support: list[Lesion]
    query: list[Lesion]

    def validate(self) -> None:
        sites = {x.site for x in self.query}
        origins = {x.site for x in self.support}
        if len(sites) != 1 or len(origins) > 1 or sites & origins:
            raise ValueError("cross-site episode required")
        records = self.support + self.query
        if any(x.role != "fit" or x.site not in DEVELOPMENT for x in records):
            raise ValueError("non-development record")
        if len({x.patient for x in records}) != len(records):
            raise ValueError("duplicate episode patient")
        for group in (self.support, self.query):
            if sum(x.label for x in group) * 2 != len(group):
                raise ValueError("unbalanced episode")


class HospitalSampler:
    def __init__(
        self, items: Sequence[Lesion], shots: int, batch: int, seed: int
    ) -> None:
        if any(i.role != "fit" or i.site not in DEVELOPMENT for i in items):
            raise ValueError("invalid training split")
        if batch < 2 or batch % 2 or shots < 0:
            raise ValueError("invalid sample size")
        self.shots = shots
        self.batch = batch
        self.seed = seed
        self.sites = {
            site: Balance([i for i in items if i.site == site])
            for site in sorted(DEVELOPMENT)
        }
        self.pairs = [
            (a, b)
            for a, left in self.sites.items()
            for b, right in self.sites.items()
            if a != b and left.capacity >= shots and right.capacity >= batch // 2
        ]
        self.pooled = Balance(items)

    def episode(self, index: int) -> Episode:
        if not self.pairs:
            raise ValueError("no eligible hospital pair")
        cycle, offset = divmod(index, len(self.pairs))
        pairs = self.pairs.copy()
        random.Random(f"{self.seed}.{cycle}").shuffle(pairs)
        source, target = pairs[offset]
        rng = random.Random(f"episode.{index}.{self.seed}")
        support = self.sites[source].draw(self.shots, rng)
        query = self.sites[target].draw(self.batch // 2, rng)
        result = Episode(support, query)
        result.validate()
        return result

    def ordinary(self, index: int) -> list[Lesion]:
        return self.pooled.draw(
            self.batch // 2, random.Random(f"pooled.{self.seed}.{index}")
        )
