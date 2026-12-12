import hashlib
import json
import os
import random
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from omegaconf import OmegaConf

MODES = (
    "paired",
    "pooled",
    "fusion",
    "photo",
    "history",
    "episodic_fusion",
    "reweight",
)
RANGES = {
    "temperature": (0.05, 0.2),
    "shots": (0, 20),
    "episodes": (1, 10),
    "adjustment": (128, 1024),
    "batch": (32, 256),
    "learning_rate": (1e-5, 1e-3),
    "decay": (0.0, 0.1),
    "calibration": (150, 400),
}


@dataclass(frozen=True)
class Published:
    temperature: float
    shots: int
    episodes: int
    adjustment: int
    batch: int
    learning_rate: float
    decay: float
    calibration: int
    lower: float
    upper: float
    alpha: float
    bootstrap: int


@dataclass(frozen=True)
class Engineering:
    side: int
    width: int
    inner_rate: float
    inner_steps: int
    alignment_weight: float
    seed: int
    pretrain_epochs: int
    mode: str
    precision: str
    workers: int
    pretrain: bool


@dataclass(frozen=True)
class Plan:
    published: Published
    engineering: Engineering

    def validate(self) -> None:
        p, e = self.published, self.engineering
        for section in (p, e):
            for key, value in asdict(section).items():
                expected = type(section).__annotations__[key]
                if type(value) is not expected and not (
                    expected is float and type(value) is int
                ):
                    raise TypeError(key)
                if isinstance(value, float) and not np.isfinite(value):
                    raise ValueError(key)
        if not 0 < p.lower < p.upper < 1 or not 0 < p.alpha < 1:
            raise ValueError("probability levels")
        if (
            min(p.batch, p.bootstrap, p.adjustment) < 2
            or p.batch % 2
            or p.adjustment % 2
        ):
            raise ValueError("paired dimensions")
        if (
            min(p.learning_rate, p.temperature, p.calibration, p.episodes) <= 0
            or min(p.shots, p.decay) < 0
        ):
            raise ValueError("optimization settings")
        if e.mode not in MODES or e.precision not in ("float32", "bfloat16"):
            raise ValueError("execution profile")
        if (
            min(
                e.inner_steps,
                e.inner_rate,
                e.pretrain_epochs,
                e.alignment_weight,
            )
            <= 0
        ):
            raise ValueError("training length or weights")
        if min(e.workers, e.seed) < 0 or e.side < 16 or e.width < 4 or e.width % 4:
            raise ValueError("encoder settings")
        if e.seed >= 2**32:
            raise ValueError("seed range")

    def in_search(self) -> bool:
        return all(
            low <= getattr(self.published, key) <= high
            for key, (low, high) in RANGES.items()
        )

    def signature(self) -> str:
        return hashlib.sha256(
            json.dumps(asdict(self), sort_keys=True).encode()
        ).hexdigest()


def plan(overrides: Iterable[str] = ()) -> Plan:
    cfg = OmegaConf.load(Path(__file__).with_name("design.yaml"))
    OmegaConf.set_struct(cfg, True)
    combined = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))
    result = Plan(
        Published(**dict(combined.published)), Engineering(**dict(combined.engineering))
    )
    result.validate()
    return result


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic(path: Path, content: Any, binary: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
    try:
        if binary:
            torch.save(content, temp)
        else:
            temp.write_text(
                json.dumps(content, indent=2, sort_keys=True, allow_nan=False) + "\n"
            )
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
