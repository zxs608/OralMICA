from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from episodes import DIMENSIONS, INPUT, Batch
from protocol import Plan


def symmetric(image: Tensor, history: Tensor, temperature: float) -> Tensor:
    if image.ndim != 2 or image.shape != history.shape or len(image) < 2:
        raise ValueError("paired matrix required")
    if temperature <= 0:
        raise ValueError("temperature")
    logits = image @ history.T / temperature
    labels = torch.arange(len(image), device=image.device)
    return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) * 0.5


def view_loss(left: Tensor, right: Tensor, temperature: float) -> Tensor:
    if left.shape != right.shape or len(left) < 2 or temperature <= 0:
        raise ValueError("view pairs")
    representations = F.normalize(torch.cat((left, right)), dim=1)
    scores = representations @ representations.T / temperature
    index = torch.arange(len(scores), device=scores.device)
    pairs = (index + len(left)) % len(scores)
    masked = scores.masked_fill(
        torch.eye(len(scores), device=scores.device, dtype=torch.bool), -torch.inf
    )
    return F.cross_entropy(masked, pairs)


class Residual(nn.Module):
    def __init__(self, source: int, width: int, stride: int) -> None:
        super().__init__()
        self.branch = nn.Sequential(
            nn.Conv2d(source, width, 3, stride, 1, bias=False),
            nn.GroupNorm(4, width),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, 1, 1, bias=False),
            nn.GroupNorm(4, width),
        )
        self.skip = (
            nn.Identity()
            if stride == 1 and source == width
            else nn.Conv2d(source, width, 1, stride, bias=False)
        )

    def forward(self, x: Tensor) -> Tensor:
        return F.silu(self.branch(x) + self.skip(x))


class Camera(nn.Module):
    def __init__(self, width: int, dim: int) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, width, 5, 2, 2, bias=False), nn.GroupNorm(4, width), nn.SiLU()
        )
        self.features = nn.Sequential(
            Residual(width, width, 1),
            Residual(width, 2 * width, 2),
            Residual(2 * width, 4 * width, 2),
            Residual(4 * width, 4 * width, 2),
        )
        self.projection = nn.Linear(4 * width, dim)

    def forward(self, image: Tensor) -> Tensor:
        if image.ndim != 4 or image.shape[1] != 3:
            raise ValueError("RGB tensor expected")
        maps = self.features(self.stem(image))
        output: Tensor = self.projection(maps.mean(dim=(-2, -1)))
        return output


class Questions(nn.Module):
    def __init__(self, width: int, dim: int) -> None:
        super().__init__()
        self.fields = nn.ModuleList(nn.Linear(length, width) for length in DIMENSIONS)
        self.combine = nn.Sequential(
            nn.LayerNorm(len(DIMENSIONS) * width),
            nn.Linear(len(DIMENSIONS) * width, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )

    def forward(self, history: Tensor) -> Tensor:
        if history.ndim != 2 or history.size(1) != INPUT:
            raise ValueError("history width")
        groups = torch.split(history, list(DIMENSIONS), dim=1)
        joined = torch.cat(
            [layer(field) for layer, field in zip(self.fields, groups, strict=True)],
            dim=1,
        )
        output: Tensor = self.combine(joined)
        return output


class Channels(NamedTuple):
    image: Tensor
    history: Tensor


class Costs(NamedTuple):
    total: Tensor
    diagnosis: Tensor
    alignment: Tensor


def adjust(features: Tensor, local: Tensor) -> Tensor:
    scale, shift = local.chunk(2)
    return F.normalize(features * (1 + scale) + shift, dim=1)


class Alignment(nn.Module):
    def __init__(self, plan: Plan, embedding_width: int | None = None) -> None:
        super().__init__()
        self.plan = plan
        e, p = plan.engineering, plan.published
        self.mode = e.mode
        dim = p.adjustment // 2
        self.camera = (
            Camera(e.width, dim)
            if embedding_width is None
            else nn.Linear(embedding_width, dim, bias=False)
        )
        self.questions = Questions(e.width, dim)
        self.local = nn.Parameter(torch.zeros(p.adjustment))
        single = e.mode in ("photo", "history")
        self.head = nn.Linear(dim if single else dim * 2, 2)
        if e.mode == "photo":
            self.questions.requires_grad_(False)
        if e.mode == "history":
            self.camera.requires_grad_(False)

    def channels(self, batch: Batch) -> Channels:
        if self.mode == "history":
            h = self.questions(batch.history)
            return Channels(torch.zeros_like(h), h)
        z = self.camera(batch.image)
        if self.mode == "photo":
            return Channels(z, torch.zeros_like(z))
        return Channels(z, self.questions(batch.history))

    def transform(self, pair: Channels, local: Tensor) -> Channels:
        return Channels(adjust(pair.image, local), adjust(pair.history, local))

    def logits(self, features: Channels) -> Tensor:
        if self.mode == "photo":
            combined = features.image
        elif self.mode == "history":
            combined = features.history
        else:
            combined = torch.cat(features, dim=1)
        output: Tensor = self.head(combined)
        return output

    def objective(self, pair: Channels, target: Tensor, local: Tensor) -> Costs:
        transformed = self.transform(pair, local)
        classification = F.cross_entropy(self.logits(transformed), target)
        if self.mode in ("fusion", "episodic_fusion", "photo", "history"):
            return Costs(classification, classification, classification.new_zeros(()))
        contrast = symmetric(*transformed, self.plan.published.temperature)
        return Costs(
            classification + self.plan.engineering.alignment_weight * contrast,
            classification,
            contrast,
        )

    def adapt(self, support: Batch | None, meta: bool) -> Tensor:
        local = self.local if meta else self.local.detach().clone().requires_grad_(True)
        if support is None:
            return local
        if self.mode == "reweight":
            return local
        with torch.set_grad_enabled(meta):
            pair = self.channels(support)
        for _ in range(self.plan.engineering.inner_steps):
            loss = self.objective(pair, support.target, local)
            gradient = torch.autograd.grad(loss.total, local, create_graph=meta)[0]
            local = local - self.plan.engineering.inner_rate * gradient
            if not meta:
                local = local.detach().requires_grad_(True)
        return local

    def forward(self, query: Batch, support: Batch | None = None) -> Costs:
        local = self.adapt(support, True)
        return self.objective(self.channels(query), query.target, local)

    def pretraining(self, left: Tensor, right: Tensor) -> Tensor:
        return view_loss(
            self.camera(left), self.camera(right), self.plan.published.temperature
        )
