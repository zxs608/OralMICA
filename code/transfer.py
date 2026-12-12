import random
from collections import Counter, defaultdict
from copy import copy, deepcopy
from typing import Iterator, Sequence

import numpy as np
import torch

from calibration import recovery
from discrimination import Summary, auc
from episodes import collate
from evaluation import Sample, Study, common, compare
from fitting import update
from registry import RESERVED, Lesion, Registry


def retraining_rows(registry: Registry, cohort: str) -> list[Lesion]:
    if cohort not in ("silent", "visible"):
        raise ValueError("independent later window required")
    historical = [row for row in registry.rows if row.cohort == "held"]
    if not historical or any(row.site not in RESERVED for row in historical):
        raise ValueError("held hospital data required")
    target = registry.select("test", cohort=cohort)
    if not target:
        raise ValueError("missing subsequent evaluation")
    sites = {x.site for x in target}
    if not sites.issubset({x.site for x in historical}):
        raise ValueError("evaluation must use retraining hospitals only")
    for site in sites:
        if not registry.select("calibration", site, cohort):
            raise ValueError("new calibration pool required")
        if not registry.select("support", site, cohort):
            raise ValueError("new adaptation pool required")
    eligible = [row for row in historical if row.trainable]
    if len({row.label for row in eligible}) != 2:
        raise ValueError("insufficient outcomes")
    future = {x.patient for x in registry.rows if x.cohort == cohort}
    if any(x.patient in future for x in historical):
        raise ValueError("overlapping retraining patients")
    return eligible


def epoch_batches(
    items: Sequence[Lesion], size: int, seed: int
) -> Iterator[list[Lesion]]:
    if size < 2 or len(items) < 2:
        raise ValueError("paired training size")
    patients: dict[str, list[Lesion]] = defaultdict(list)
    for item in items:
        patients[item.patient].append(item)
    rng = random.Random(seed)
    count = (len(items) + size - 1) // size
    if max(map(len, patients.values())) > count:
        raise ValueError("patient repeats exceed available batches")
    if len(items) < 2 * count:
        raise ValueError("unpaired final batch")
    buckets: list[list[Lesion]] = [[] for _ in range(count)]
    groups = list(patients.values())
    rng.shuffle(groups)
    groups.sort(key=len, reverse=True)
    offset = 0
    for group in groups:
        rng.shuffle(group)
        for row in group:
            buckets[offset].append(row)
            offset = (offset + 1) % count
    for batch in buckets:
        rng.shuffle(batch)
        yield batch


def refit(base: Study, items: Sequence[Lesion]) -> tuple[Study, Summary]:
    model = deepcopy(base.model)
    if any(row.cohort != "held" or not row.trainable for row in items):
        raise ValueError("invalid full training frame")
    model.train()
    p, e = base.p, base.e
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=p.learning_rate, weight_decay=p.decay
    )
    total = 0.0
    batches = 0
    seen = 0
    for rows in epoch_batches(items, p.batch, e.seed):
        batch = collate(rows, e.side).to(base.device)
        costs = model(batch)
        update(model, costs.total, optimizer)
        total += float(costs.total.detach()) * len(batch)
        batches += 1
        seen += len(batch)
    fitted = copy(base)
    fitted.model = model.eval()
    return fitted, {
        "paired_rows": seen,
        "batches": batches,
        "loss": total / seen,
        "sites": dict(Counter(x.site for x in items)),
    }


def assessment(study: Study, cohort: str, shots: int) -> Sample:
    sample, _ = study.cohort(cohort, shots)
    if sample is None:
        raise ValueError("no binary evaluation cases")
    return sample


def contrast(
    zero: Sample, adapted: Sample, full: Sample, repeats: int, seed: int
) -> Summary:
    a, b, c = common([zero, adapted, full])
    if any(len(x.items) != len(a.items) for x in (zero, adapted, full)):
        raise ValueError("comparison frames differ")
    baseline = auc(a.labels, a.scores)
    adjusted = auc(b.labels, b.scores)
    ceiling = auc(c.labels, c.scores)
    return {
        "zero": baseline,
        "adapted": adjusted,
        "retrained": ceiling,
        "fraction_recovered": recovery(baseline, adjusted, ceiling),
        "adapted_vs_zero": compare(b, a, repeats, seed),
        "adapted_vs_retrained": compare(b, c, repeats, seed),
    }


def full_comparison(study: Study, cohort: str) -> Summary:
    rows = retraining_rows(study.registry, cohort)
    zero = assessment(study, cohort, 0)
    adapted = assessment(study, cohort, study.p.shots)
    fitted, training = refit(study, rows)
    retrained = assessment(fitted, cohort, 0)
    return {
        "training": training,
        "evaluation": contrast(
            zero, adapted, retrained, study.p.bootstrap, study.e.seed
        ),
    }


def concordance_by_site(samples: dict[str, Sample], cut: float) -> Summary:
    from evaluation import disagreement

    needed = ("paired", "photo", "history", "pooled")
    groups = {key: samples[key].groups("site") for key in needed}
    result: Summary = {}
    for site in sorted(groups["paired"]):
        photo = groups["photo"][site]
        history = groups["history"][site]
        for name in ("paired", "pooled"):
            scores = disagreement(groups[name][site], photo, history, cut)
            result.setdefault(site, {})[name] = scores
    return result


def support_sensitivity(study: Study, cohort: str, seeds: Sequence[int]) -> Summary:
    from dataclasses import replace

    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("distinct adaptation seeds required")
    variants = []
    baseline = assessment(study, cohort, 0)
    for seed in seeds:
        if seed < 0:
            raise ValueError("negative draw seed")
        replicate = copy(study)
        replicate.e = replace(study.e, seed=seed)
        paired = assessment(replicate, cohort, study.p.shots)
        a, b = common([baseline, paired])
        variants.append(
            {
                "seed": seed,
                "n": len(a.labels),
                "auc": auc(b.labels, b.scores),
                "gain": auc(b.labels, b.scores) - auc(a.labels, a.scores),
                "absolute_change": float(np.abs(a.scores - b.scores).mean()),
            }
        )
    gains = np.array([x["gain"] for x in variants])
    return {
        "draws": variants,
        "mean_gain": float(gains.mean()),
        "sample_sd": float(gains.std(ddof=1)),
        "range": [float(gains.min()), float(gains.max())],
    }
