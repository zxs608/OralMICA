import random
from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np
import torch
from scipy.special import logit
from torch import Tensor

from alignment import Alignment
from calibration import Scaling, Sets, band_counts, sweep
from discrimination import (
    Counts,
    Labels,
    Summary,
    Vector,
    calibration,
    decision_curve,
    delong,
    discrimination,
    paired_bootstrap,
    paired_delong,
    ratio,
    reliability,
)
from episodes import STRESS, Balance, chunks, collate
from registry import FIELDS, TARGETS, Lesion, Registry, choice


@dataclass(frozen=True)
class Sample:
    items: list[Lesion]
    labels: Labels
    scores: Vector
    negative: Labels
    positive: Labels

    def __post_init__(self) -> None:
        if not self.items or any(
            len(x) != len(self.items)
            for x in (self.labels, self.scores, self.negative, self.positive)
        ):
            raise ValueError("incomplete sample")
        if len(set(self.keys())) != len(self.items):
            raise ValueError("duplicate assessment")
        if any(x.label != int(y) for x, y in zip(self.items, self.labels, strict=True)):
            raise ValueError("label mismatch")

    def keys(self) -> list[str]:
        return [x.lesion for x in self.items]

    def subset(self, idx: Sequence[int]) -> "Sample":
        return Sample(
            [self.items[i] for i in idx],
            self.labels[list(idx)],
            self.scores[list(idx)],
            self.negative[list(idx)],
            self.positive[list(idx)],
        )

    def groups(self, key: str) -> dict[str, "Sample"]:
        partition: dict[str, list[int]] = {}
        for i, item in enumerate(self.items):
            partition.setdefault(item.group(key), []).append(i)
        return {k: self.subset(idx) for k, idx in partition.items()}

    def compact(self, lower: float, upper: float) -> Summary:
        result = band_counts(
            self.labels, self.scores, self.negative, self.positive, lower, upper
        )
        coverage = np.where(self.labels, self.positive, self.negative)
        return {
            **result,
            **delong(self.labels, self.scores),
            **calibration(self.labels, self.scores),
            "coverage": float(coverage.mean()),
        }

    def detailed(self, lower: float, upper: float) -> Summary:
        y, p = self.labels, self.scores
        metrics = self.compact(lower, upper)
        metrics["discrimination"] = discrimination(y, p)
        metrics["reliability"] = reliability(y, p)
        metrics["net_benefit"] = decision_curve(y, p)
        metrics["thresholds"] = sweep(y, p, self.negative, self.positive, upper)
        metrics["raw_cut"] = Counts.from_arrays(y, p >= lower).summary()
        metrics["subgroups"] = {
            key: {
                name: part.compact(lower, upper)
                for name, part in self.groups(key).items()
            }
            for key in ("skin", "age_band", "sex", "betel", "site", "device")
        }
        return metrics


def combine(parts: Sequence[Sample]) -> Sample:
    if not parts:
        raise ValueError("no evaluable sites")
    items = [item for part in parts for item in part.items]
    return Sample(
        items,
        np.concatenate([x.labels for x in parts]),
        np.concatenate([x.scores for x in parts]),
        np.concatenate([x.negative for x in parts]),
        np.concatenate([x.positive for x in parts]),
    )


def common(samples: Sequence[Sample]) -> list[Sample]:
    if not samples:
        raise ValueError("samples required")
    indices = [{name: i for i, name in enumerate(x.keys())} for x in samples]
    keys = sorted(set.intersection(*(set(mapping) for mapping in indices)))
    if not keys:
        raise ValueError("no paired observations")
    result = [
        x.subset([mapping[k] for k in keys])
        for x, mapping in zip(samples, indices, strict=True)
    ]
    if any(not np.array_equal(x.labels, result[0].labels) for x in result[1:]):
        raise ValueError("inconsistent references")
    return result


def compare(first: Sample, second: Sample, repeats: int, seed: int) -> Summary:
    a, b = common([first, second])
    if len(np.unique(a.labels)) < 2:
        raise ValueError("comparison requires both labels")
    return {
        "paired_n": len(a.items),
        "delong": paired_delong(a.labels, a.scores, b.scores),
        "bootstrap": paired_bootstrap(a.labels, a.scores, b.scores, repeats, seed),
    }


def disagreement(joint: Sample, photo: Sample, history: Sample, cut: float) -> Summary:
    paired, images, answers = common([joint, photo, history])
    result: Summary = {}
    for high_image in (False, True):
        for high_history in (False, True):
            mask = ((images.scores >= cut) == high_image) & (
                (answers.scores >= cut) == high_history
            )
            name = f"photo_{int(high_image)}_history_{int(high_history)}"
            y = paired.labels[mask]
            row: Summary = {"n": len(y), "cancers": int(y.sum())}
            if len(y):
                for key, group in [
                    ("combined", paired),
                    ("photo", images),
                    ("history", answers),
                ]:
                    row[key] = delong(y, group.scores[mask])["auc"]
                if row["combined"] is not None:
                    row["gain"] = row["combined"] - max(row["photo"], row["history"])
            result[name] = row
    return result


def individual_fields(items: Sequence[Lesion]) -> Summary:
    result: Summary = {}
    for name in ("duration", "induration"):
        index = FIELDS.index(name)
        valid = [x for x in items if x.binary and x.answers[index]]
        if not valid:
            continue
        values = [
            (
                float(x.answers[index])
                if name == "duration"
                else float(x.answers[index] == "yes")
            )
            for x in valid
        ]
        maximum = max(1.0, max(values))
        result[name] = delong([x.label for x in valid], np.array(values) / maximum)
    return result


def exclusions(items: Sequence[Lesion]) -> Summary:
    failed = sum(not x.quality for x in items)
    missing = sum(x.quality and not x.complete for x in items)
    third = sum(x.quality and x.complete and not x.binary for x in items)
    valid = sum(x.trainable for x in items)
    return {
        "total": len(items),
        "quality_failure": failed,
        "missing_history": missing,
        "separate_dysplasia": third,
        "binary_assessed": valid,
        "all_dysplasia": sum(x.label == 2 for x in items),
        "photo_coverage": ratio(len(items) - failed, len(items)),
    }


def flow_summary(sites: dict[str, Summary]) -> Summary:
    total = sum(row["total"] for row in sites.values())
    failures = sum(row["quality_failure"] for row in sites.values())
    missing = sum(
        row["missing_history"] + row.get("additional_abstentions", 0)
        for row in sites.values()
    )
    separate = sum(row["separate_dysplasia"] for row in sites.values())
    analysed = sum(row["binary_assessed"] for row in sites.values())
    if failures + missing + separate + analysed != total:
        raise ValueError("unaccounted observation")
    ambiguous = sum(row.get("sets", {}).get("both", 0) for row in sites.values())
    empty = sum(row.get("sets", {}).get("empty", 0) for row in sites.values())
    abstentions = missing + ambiguous + empty
    return {
        "records": total,
        "failed_photographs": failures,
        "missing_history": missing,
        "third_label_complete": separate,
        "binary_scores": analysed,
        "both_labels": ambiguous,
        "empty_sets": empty,
        "abstentions": abstentions,
        "abstention_fraction_among_reached": ratio(abstentions, total - failures),
        "binary_fraction": ratio(analysed, total),
    }


class Study:
    def __init__(
        self, model: Alignment, registry: Registry, device: torch.device
    ) -> None:
        self.model = model.to(device).eval()
        self.p = model.plan.published
        self.e = model.plan.engineering
        self.registry = registry
        self.device = device
        development = [r for r in registry.select("scale") if r.trainable]
        if not development:
            raise ValueError("independent development scaling split required")
        raw = self._margins(development, self.model.local)
        self.scale = Scaling.fit([r.label for r in development], raw)

    @torch.no_grad()
    def _margins(
        self, items: Sequence[Lesion], local: Tensor, stress: str = "clean"
    ) -> Vector:
        values = []
        for segment in chunks(items, self.p.batch):
            batch = collate(segment, self.e.side, stress).to(self.device)
            pair = self.model.channels(batch)
            logits = self.model.logits(self.model.transform(pair, local))
            values.extend((logits[:, 1] - logits[:, 0]).cpu().tolist())
        return np.asarray(values, dtype=float)

    def adjustment(self, site: str, cohort: str, shots: int) -> tuple[Tensor, float]:
        if shots == 0:
            return self.model.local.detach(), 0.0
        support = self.registry.pool("support", site, cohort)
        selected = Balance(support).draw(shots, random.Random(f"{self.e.seed}-{site}"))
        batch = collate(selected, self.e.side).to(self.device)
        local = self.model.adapt(batch, False).detach()
        shift = 0.0
        if self.e.mode == "reweight":
            raw = self._margins(selected, local)
            probs = self.scale.apply(raw)
            shift = float(logit(0.5) - logit(np.clip(probs.mean(), 1e-6, 1 - 1e-6)))
        return local, shift

    def site(
        self, site: str, cohort: str, shots: int, stress: str
    ) -> tuple[Sample | None, Summary]:
        choice(stress, STRESS)
        choice(cohort, TARGETS)
        items = self.registry.select("test", site, cohort)
        if stress == "phone":
            items = [x for x in items if x.device == "phone"]
        info = exclusions(items)
        eligible = [x for x in items if x.trainable]
        if stress == "missing":
            info["additional_abstentions"] = len(eligible)
            info["binary_assessed"] = 0
            return None, info
        if not eligible:
            return None, info
        local, shift = self.adjustment(site, cohort, shots)
        scale = Scaling(self.scale.intercept + shift, self.scale.slope)
        cal = [
            x for x in self.registry.pool("calibration", site, cohort) if x.trainable
        ]
        if len(cal) != self.p.calibration:
            raise ValueError("supply exact independent calibration sample per hospital")
        prob = scale.apply(self._margins(cal, local))
        sets = Sets.fit(
            site, [x.label for x in cal], prob, self.p.alpha, self.p.calibration
        )
        y = np.array([x.label for x in eligible], dtype=np.int64)
        p = scale.apply(self._margins(eligible, local, stress))
        neg, pos = sets.membership(site, p)
        info["sets"] = sets.evaluate(site, y, p, self.p.lower, self.p.upper)
        info["adapter_norm"] = float((local - self.model.local.detach()).norm())
        info["prior_shift"] = shift
        return Sample(eligible, y, p, neg.astype(np.int64), pos.astype(np.int64)), info

    def cohort(
        self, name: str, shots: int | None = None, stress: str = "clean"
    ) -> tuple[Sample | None, Summary]:
        choice(name, TARGETS)
        k = self.p.shots if shots is None else shots
        sites = sorted({i.site for i in self.registry.select("test", cohort=name)})
        if not sites:
            raise ValueError("absent test cohort")
        parts = []
        report: Summary = {
            "sites": {},
            "shots": k,
            "stress": stress,
            "scaling": asdict(self.scale),
        }
        for site in sites:
            subset, details = self.site(site, name, k, stress)
            report["sites"][site] = details
            if subset is not None:
                parts.append(subset)
        report["flow"] = flow_summary(report["sites"])
        if not parts:
            return None, report
        sample = combine(parts)
        report["metrics"] = sample.detailed(self.p.lower, self.p.upper)
        report["single_fields"] = individual_fields(sample.items)
        return sample, report

    def adaptation_curve(self, name: str) -> Summary:
        result: Summary = {}
        baseline = None
        for k in (0, 1, 5, 10, 20):
            sample, row = self.cohort(name, k)
            if sample is None:
                raise ValueError("no eligible cases")
            if baseline is None:
                baseline = sample
            else:
                row["vs_zero"] = compare(
                    sample, baseline, self.p.bootstrap, self.e.seed
                )
            result[str(k)] = row
        return result

    def perturbations(self, name: str) -> Summary:
        clean, base = self.cohort(name)
        if clean is None:
            raise ValueError("empty clean assessment")
        result: Summary = {"clean": base}
        for stress in STRESS[1:]:
            if self.registry.embedding_width is not None and stress not in (
                "phone",
                "missing",
            ):
                result[stress] = {
                    "status": "BLOCKED",
                    "reason": "raw photographs required",
                }
                continue
            part, row = self.cohort(name, stress=stress)
            if part is not None and len(np.unique(part.labels)) == 2:
                row["vs_clean"] = compare(part, clean, self.p.bootstrap, self.e.seed)
            result[stress] = row
        return result
