from typing import Callable, Sequence

import torch
from torch import Tensor
from torch import distributed as dist
from torch.distributed.nn.functional import all_gather

from alignment import Alignment, Channels, Costs, view_loss
from episodes import Batch, collate
from registry import Lesion


def bounds(total: int, rank: int, world: int) -> tuple[int, int]:
    if total < world or world < 1 or not 0 <= rank < world:
        raise ValueError("invalid global batch partition")
    width, extra = divmod(total, world)
    begin = rank * width + min(rank, extra)
    end = begin + width + int(rank < extra)
    return begin, end


def joined(local: Tensor, total: int) -> Tensor:
    world = dist.get_world_size()
    rank = dist.get_rank()
    begin, end = bounds(total, rank, world)
    if local.size(0) != end - begin:
        raise ValueError("incorrect local batch")
    maximum = (total + world - 1) // world
    padding = maximum - len(local)
    padded = torch.nn.functional.pad(local, (0, 0, 0, padding))
    gather: Callable[[Tensor], tuple[Tensor, ...]] = all_gather
    parts = gather(padded.contiguous())
    rows = []
    for worker, part in enumerate(parts):
        start, stop = bounds(total, worker, world)
        rows.append(part[: stop - start])
    return torch.cat(rows, dim=0)


def distributed_loss(
    model: Alignment,
    query: Sequence[Lesion],
    support: Batch | None,
    device: torch.device,
) -> Costs:
    total = len(query)
    start, stop = bounds(total, dist.get_rank(), dist.get_world_size())
    batch = collate(query[start:stop], model.plan.engineering.side).to(device)
    pair = model.channels(batch)
    z = joined(pair.image, total)
    t = joined(pair.history, total)
    target = torch.tensor([x.label for x in query], device=device)
    local = model.adapt(support, True)
    return model.objective(Channels(z, t), target, local)


def distributed_views(
    model: Alignment, left: Tensor, right: Tensor, device: torch.device
) -> Tensor:
    n = len(left)
    world = dist.get_world_size()
    if n < world:
        return model.pretraining(left.to(device), right.to(device))
    start, stop = bounds(n, dist.get_rank(), world)
    first = joined(model.camera(left[start:stop].to(device)), n)
    second = joined(model.camera(right[start:stop].to(device)), n)
    return view_loss(first, second, model.plan.published.temperature)
