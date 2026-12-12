from dataclasses import dataclass
from math import ceil, log, sqrt
from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import expit

from discrimination import (
    Counts,
    Summary,
    Vector,
    aligned,
    binary,
    logistic_fit,
    probabilities,
    ratio,
    vector,
)


@dataclass(frozen=True)
class Scaling:
    intercept: float
    slope: float

    @classmethod
    def fit(cls, labels: ArrayLike, raw: ArrayLike) -> "Scaling":
        params = logistic_fit(labels, raw)
        if params is None or params[1] <= 0:
            raise ValueError("development scaling not identifiable")
        return cls(*params)

    def apply(self, raw: ArrayLike) -> Vector:
        return np.asarray(expit(self.intercept + self.slope * vector(raw)), dtype=float)


@dataclass(frozen=True)
class Sets:
    site: str
    quantile: float
    n: int
    alpha: float

    @classmethod
    def fit(
        cls,
        site: str,
        labels: ArrayLike,
        scores: ArrayLike,
        alpha: float,
        required: int,
    ) -> "Sets":
        y, p = aligned(labels, scores)
        if not 0 < alpha < 1 or not site or len(y) != required:
            raise ValueError("site calibration protocol")
        nonconformity = np.where(y == 1, 1 - p, p)
        rank = ceil((len(y) + 1) * (1 - alpha))
        threshold = (
            1.0
            if rank > len(y)
            else float(np.partition(nonconformity, rank - 1)[rank - 1])
        )
        return cls(site, threshold, len(y), alpha)

    def membership(self, site: str, scores: ArrayLike) -> tuple[
        np.ndarray[tuple[int, ...], np.dtype[np.bool_]],
        np.ndarray[tuple[int, ...], np.dtype[np.bool_]],
    ]:
        if self.site != site:
            raise ValueError("wrong calibration site")
        p = probabilities(scores)
        return p <= self.quantile, (1 - p) <= self.quantile

    def evaluate(
        self,
        site: str,
        labels: ArrayLike,
        scores: ArrayLike,
        lower: float,
        upper: float,
    ) -> Summary:
        y, p = aligned(labels, scores)
        neg, pos = self.membership(site, p)
        included = np.where(y == 1, pos, neg)
        bands = band_counts(y, p, neg, pos, lower, upper)
        return {
            **bands,
            "coverage": float(included.mean()),
            "coverage_negative": ratio(
                int(included[y == 0].sum()), int((y == 0).sum())
            ),
            "coverage_positive": ratio(int(included[y == 1].sum()), int(y.sum())),
            "mean_size": float((neg.astype(int) + pos).mean()),
            "both": int((neg & pos).sum()),
            "empty": int((~neg & ~pos).sum()),
            "nominal": 1 - self.alpha,
            "calibration_size": self.n,
            "quantile": self.quantile,
        }


def band_counts(
    labels: ArrayLike,
    scores: ArrayLike,
    negative: ArrayLike,
    positive: ArrayLike,
    lower: float,
    upper: float,
) -> Summary:
    y, p = aligned(labels, scores)
    neg = binary(negative).astype(bool)
    pos = binary(positive).astype(bool)
    if len(neg) != len(y) or len(pos) != len(y):
        raise ValueError("set length")
    if not 0 < lower < upper < 1:
        raise ValueError("cuts")
    defer = (p < lower) & neg & ~pos
    urgent = (p >= upper) & pos & ~neg
    middle = ~(defer | urgent)
    abstained = neg == pos
    counts = Counts.from_arrays(y, ~defer)
    return {
        "bands": {
            "defer": int(defer.sum()),
            "biopsy": int(middle.sum()),
            "urgent": int(urgent.sum()),
        },
        "cancers": {
            "defer": int(y[defer].sum()),
            "biopsy": int(y[middle].sum()),
            "urgent": int(y[urgent].sum()),
        },
        "abstentions": int(abstained.sum()),
        "indeterminate_probability": int(((p >= lower) & (p < upper)).sum()),
        "operating": counts.summary(),
    }


def sweep(
    labels: ArrayLike,
    scores: ArrayLike,
    negative: ArrayLike,
    positive: ArrayLike,
    upper: float,
    grid: Sequence[float] | None = None,
) -> list[Summary]:
    cuts = grid if grid is not None else [i / 100 for i in range(10, 31)]
    rows = []
    for lower in cuts:
        report = band_counts(labels, scores, negative, positive, lower, upper)
        rows.append(
            {"cut": lower, **report["operating"], "urgent": report["bands"]["urgent"]}
        )
    return rows


def appendix_harms(probability: float, fp: float, fn: float, defer: float) -> Summary:
    probabilities([probability])
    vector([fp, fn, defer])
    if not 0 < defer < fp < fn:
        raise ValueError("ordered harms required")
    printed = {
        "biopsy": (1 - probability) * fp,
        "defer": defer,
        "urgent": probability * defer,
    }
    cuts = (1 - defer / fp, 1 - defer / fn)
    rule = (
        "defer"
        if probability < cuts[0]
        else "urgent" if probability >= cuts[1] else "biopsy"
    )
    best = min(printed.values())
    return {
        "printed": printed,
        "prose_urgent": (1 - probability) * defer,
        "cuts": cuts,
        "rule": rule,
        "optimal": sorted(k for k, v in printed.items() if v == best),
        "excess": printed[rule] - best,
    }


def calibration_rate(n: int, delta: float) -> float:
    if n <= 0 or not 0 < delta < 1:
        raise ValueError("finite sample parameters")
    return sqrt(log(1 / delta) / n)


def shift_bound(alpha: float, total_variation: float) -> float:
    probabilities([alpha, total_variation])
    return max(0.0, 1 - alpha - 2 * total_variation)


def drift_bound(lipschitz: float, distance: float) -> float:
    if min(vector([lipschitz, distance])) < 0:
        raise ValueError("negative shift")
    return 2 * lipschitz * distance


def recovery(zero: float, adapted: float, full: float) -> float | None:
    probabilities([zero, adapted, full])
    return ratio(adapted - zero, full - zero)
