import logging
import os
import random
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
from torch import Tensor
from torch import distributed as dist
from torch.utils.data import DataLoader

from alignment import Alignment, Costs
from episodes import HospitalSampler, Views, collate
from parallel_pairs import distributed_loss, distributed_views
from protocol import Plan, atomic, set_seed
from registry import Registry


@contextmanager
def process_group() -> Iterator[torch.device]:
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if torch.cuda.is_available():
        local = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(local)
        device = torch.device("cuda", local)
    else:
        device = torch.device("cpu")
    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        yield device
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def rank() -> int:
    return dist.get_rank() if dist.is_initialized() else 0


def world_size() -> int:
    return dist.get_world_size() if dist.is_initialized() else 1


def random_state() -> dict[str, Any]:
    state: Any = np.random.get_state()
    return {
        "torch": torch.get_rng_state(),
        "python": random.getstate(),
        "numpy": (state[0], state[1].tolist(), *state[2:]),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    array = state["numpy"]
    np.random.set_state((array[0], np.asarray(array[1], dtype=np.uint32), *array[2:]))
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def finite(value: Tensor) -> None:
    valid = torch.isfinite(value.detach()).all().int()
    if dist.is_initialized():
        dist.all_reduce(valid, op=dist.ReduceOp.MIN)
    if not valid.item():
        raise FloatingPointError("nonfinite training value")


def update(
    module: torch.nn.Module, loss: Tensor, optimizer: torch.optim.Optimizer
) -> float:
    finite(loss)
    optimizer.zero_grad(set_to_none=True)
    torch.autograd.backward(loss)
    params = [p for p in module.parameters() if p.grad is not None]
    if not params:
        raise RuntimeError("no gradients")
    if dist.is_initialized():
        for p in params:
            if p.grad is not None:
                dist.all_reduce(p.grad)
                p.grad.div_(world_size())
    norm = torch.linalg.vector_norm(
        torch.stack([p.grad.norm() for p in params if p.grad is not None])
    )
    finite(norm)
    optimizer.step()
    return float(norm)


def load_weights(model: Alignment, file: Path, fingerprint: str) -> dict[str, Any]:
    state: dict[str, Any] = torch.load(file, map_location="cpu", weights_only=True)
    if state["registry"] != fingerprint:
        raise ValueError("registry mismatch")
    if state["settings"] != model.plan.signature():
        raise ValueError("plan mismatch")
    model.load_state_dict(state["weights"], strict=True)
    return state


class Training:
    def __init__(self, registry: Registry, plan: Plan, device: torch.device) -> None:
        plan.validate()
        set_seed(plan.engineering.seed)
        self.registry = registry
        self.plan = plan
        self.device = device
        self.model = Alignment(plan, registry.embedding_width).to(device)
        p, e = plan.published, plan.engineering
        self.optim = torch.optim.AdamW(
            self.model.parameters(), lr=p.learning_rate, weight_decay=p.decay
        )
        self.sampler = HospitalSampler(registry.select("fit"), p.shots, p.batch, e.seed)
        self.steps = 0
        self.epochs = 0
        self.pretrain_required = (
            e.pretrain and e.mode != "history" and registry.embedding_width is None
        )
        self.history: list[dict[str, float]] = []

    def save(self, path: Path) -> None:
        if rank() == 0:
            atomic(
                path,
                {
                    "settings": self.plan.signature(),
                    "registry": self.registry.fingerprint,
                    "weights": self.model.state_dict(),
                    "optimizer": self.optim.state_dict(),
                    "steps": self.steps,
                    "epochs": self.epochs,
                    "history": self.history,
                    "seed": self.plan.engineering.seed,
                    "random": random_state(),
                    "world": world_size(),
                },
                True,
            )
        if dist.is_initialized():
            dist.barrier()

    def resume(self, path: Path) -> None:
        state = load_weights(self.model, path, self.registry.fingerprint)
        if (
            state["world"] != world_size()
            or state["seed"] != self.plan.engineering.seed
        ):
            raise ValueError("incompatible restart")
        self.optim.load_state_dict(state["optimizer"])
        self.steps = state["steps"]
        self.epochs = state["epochs"]
        self.history = state["history"]
        restore(state["random"])

    def pretrain_epoch(self, exclude_site: str | None = None) -> float:
        e = self.plan.engineering
        if self.steps or not self.pretrain_required or self.epochs >= e.pretrain_epochs:
            raise ValueError("pretraining stage closed")
        images = [
            x for x in self.registry.select("unlabelled") if x.site != exclude_site
        ]
        views = Views(images, e.side, e.seed + self.epochs)
        generator = torch.Generator().manual_seed(e.seed + self.epochs)
        loader = DataLoader(
            views,
            batch_size=self.plan.published.batch,
            shuffle=True,
            generator=generator,
            num_workers=e.workers,
        )
        self.model.train()
        total = 0.0
        seen = 0
        for left, right in loader:
            if len(left) < 2:
                continue
            with torch.autocast(
                self.device.type,
                dtype=torch.bfloat16,
                enabled=e.precision == "bfloat16",
            ):
                loss = (
                    distributed_views(self.model, left, right, self.device)
                    if world_size() > 1
                    else self.model.pretraining(
                        left.to(self.device), right.to(self.device)
                    )
                )
            update(self.model.camera, loss, self.optim)
            total += float(loss.detach()) * len(left)
            seen += len(left)
        self.epochs += 1
        if self.epochs == e.pretrain_epochs:
            self.optim.state.clear()
        return total / seen

    def step(self) -> dict[str, float]:
        p, e = self.plan.published, self.plan.engineering
        if self.pretrain_required and self.epochs < e.pretrain_epochs:
            raise RuntimeError("pretraining required")
        if self.steps >= p.episodes:
            raise RuntimeError("episode budget exhausted")
        self.model.train()
        support = None
        if e.mode in ("paired", "episodic_fusion", "reweight"):
            episode = self.sampler.episode(self.steps)
            query = episode.query
            if episode.support and e.mode != "reweight":
                support = collate(episode.support, e.side).to(self.device)
        else:
            query = self.sampler.ordinary(self.steps)
        with torch.autocast(
            self.device.type, dtype=torch.bfloat16, enabled=e.precision == "bfloat16"
        ):
            if world_size() > 1:
                costs: Costs = distributed_loss(self.model, query, support, self.device)
            else:
                batch = collate(query, e.side).to(self.device)
                costs = self.model(batch, support)
        norm = update(self.model, costs.total, self.optim)
        self.steps += 1
        row = {
            "step": self.steps,
            "loss": float(costs.total.detach()),
            "alignment": float(costs.alignment.detach()),
            "diagnosis": float(costs.diagnosis.detach()),
            "gradient": norm,
        }
        self.history.append(row)
        return row

    def fit(self, path: Path) -> None:
        if self.pretrain_required:
            while self.epochs < self.plan.engineering.pretrain_epochs:
                loss = self.pretrain_epoch()
                logging.info("view loss %.6g", loss)
                self.save(path)
        while self.steps < self.plan.published.episodes:
            row = self.step()
            logging.info("training %s", row)
            self.save(path)
