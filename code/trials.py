import random
from dataclasses import asdict, replace
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from alignment import Alignment
from discrimination import Summary, auc
from episodes import Balance, chunks, collate
from evaluation import Sample, Study, compare, disagreement
from fitting import Training, load_weights
from protocol import MODES, RANGES, Plan
from registry import DEVELOPMENT, Lesion, Registry
from transfer import concordance_by_site


def variants(base: Plan) -> dict[str, Plan]:
    return {
        key: replace(base, engineering=replace(base.engineering, mode=key))
        for key in MODES
    }


def named_trials(base: Plan, path: Path) -> list[Plan]:
    from registry import read_table

    trials = []
    seen = set()
    for row in read_table(path, tuple(RANGES)):
        changes = {k: type(getattr(base.published, k))(v) for k, v in row.items()}
        cfg = replace(base, published=replace(base.published, **changes))
        cfg.validate()
        if not cfg.in_search():
            raise ValueError("trial outside Table 1")
        key = cfg.signature()
        if key in seen:
            raise ValueError("duplicate setting")
        seen.add(key)
        trials.append(cfg)
    if not trials:
        raise ValueError("empty trial list")
    return trials


def train_series(
    settings: dict[str, Plan],
    registry: Registry,
    folder: Path,
    device: torch.device,
    resume: bool,
) -> None:
    for name, config in settings.items():
        file = folder / (name + ".pt")
        training = Training(registry, config, device)
        if file.exists():
            if not resume:
                raise FileExistsError("existing training state")
            training.resume(file)
        training.fit(file)


def open_study(
    cfg: Plan, path: Path, registry: Registry, device: torch.device
) -> Study:
    model = Alignment(cfg, registry.embedding_width)
    state = load_weights(model, path, registry.fingerprint)
    if state["steps"] != cfg.published.episodes:
        raise ValueError("unfinished fit")
    return Study(model, registry, device)


def ablations(
    cfg: Plan, registry: Registry, folder: Path, device: torch.device, cohort: str
) -> Summary:
    reports: Summary = {}
    samples: dict[str, Sample] = {}
    for name, variant in variants(cfg).items():
        study = open_study(variant, folder / (name + ".pt"), registry, device)
        sample, report = study.cohort(cohort)
        if sample is None:
            raise ValueError("no assessable observations")
        samples[name] = sample
        reports[name] = report
    joint = samples["paired"]
    for name, sample in samples.items():
        if name != "paired":
            reports[name]["vs_joint"] = compare(
                sample, joint, cfg.published.bootstrap, cfg.engineering.seed
            )
        if name in ("paired", "pooled", "fusion", "episodic_fusion"):
            reports[name]["discordance"] = disagreement(
                sample, samples["photo"], samples["history"], cfg.published.lower
            )
    reports["site_discordance"] = concordance_by_site(samples, cfg.published.lower)
    return reports


def development_split(
    items: Sequence[Lesion], seed: int, shots: int, calibration: int
) -> tuple[list[Lesion], list[Lesion], list[Lesion]]:
    if not items or len({i.site for i in items}) != 1:
        raise ValueError("single validation hospital required")
    if any(i.role != "fit" or i.site not in DEVELOPMENT for i in items):
        raise ValueError("search restricted to fit records")
    rng = random.Random(seed)
    support = Balance(items).draw(shots, rng)
    used = {i.patient for i in support}
    remaining = [i for i in items if i.trainable and i.patient not in used]
    rng.shuffle(remaining)
    reserved: list[Lesion] = []
    for item in remaining:
        if len(reserved) >= calibration:
            break
        if item.patient not in used:
            reserved.append(item)
            used.add(item.patient)
    query = [x for x in remaining if x.patient not in used]
    if len(reserved) != calibration or len({x.label for x in query}) != 2:
        raise ValueError("inadequate development holdout")
    return support, reserved, query


def validation_fold(training: Training, site: str) -> Summary:
    from calibration import Sets
    from episodes import HospitalSampler

    cfg = training.plan
    p, e = cfg.published, cfg.engineering
    eligible = training.registry.select("fit", site)
    support, cal, query = development_split(eligible, e.seed, p.shots, p.calibration)
    train = [x for x in training.registry.select("fit") if x.site != site]
    training.sampler = HospitalSampler(train, p.shots, p.batch, e.seed)
    if training.pretrain_required:
        while training.epochs < e.pretrain_epochs:
            training.pretrain_epoch(exclude_site=site)
    for _ in range(p.episodes):
        training.step()
    model = training.model.eval()
    local = model.adapt(
        collate(support, e.side).to(training.device) if support else None, False
    )
    scores = []
    with torch.no_grad():
        for rows in chunks(cal + query, p.batch):
            batch = collate(rows, e.side).to(training.device)
            pair = model.transform(model.channels(batch), local)
            values = model.logits(pair).softmax(1)[:, 1]
            scores.extend(values.cpu().tolist())
    sets = Sets.fit(
        site, [x.label for x in cal], scores[: len(cal)], p.alpha, p.calibration
    )
    y = [x.label for x in query]
    prob = scores[len(cal) :]
    return {
        "site": site,
        "n": len(query),
        "auc": auc(y, prob),
        "sets": sets.evaluate(site, y, prob, p.lower, p.upper),
    }


def search(cfg: Plan, registry: Registry, path: Path, device: torch.device) -> Summary:
    trials = named_trials(cfg, path)
    reports: list[Summary] = []
    for trial in trials:
        folds = []
        for site in sorted(DEVELOPMENT):
            training = Training(registry, trial, device)
            report = validation_fold(training, site)
            folds.append(report)
        mean = float(np.mean([x["auc"] for x in folds]))
        reports.append(
            {"published": asdict(trial.published), "macro_auc": mean, "folds": folds}
        )
    best = max(range(len(reports)), key=lambda i: float(reports[i]["macro_auc"]))
    return {"settings": reports, "best_index": best}
