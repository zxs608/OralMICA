import math
from dataclasses import asdict, dataclass
from typing import Any, Callable, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import stats
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, roc_curve

Vector = NDArray[np.float64]
Labels = NDArray[np.int64]
Summary = dict[str, Any]


def vector(values: ArrayLike) -> Vector:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or not len(array) or not np.isfinite(array).all():
        raise ValueError("finite vector required")
    return array


def probabilities(values: ArrayLike) -> Vector:
    result = vector(values)
    if np.any((result < 0) | (result > 1)):
        raise ValueError("invalid probability")
    return result


def binary(values: ArrayLike) -> Labels:
    raw = vector(values)
    if not np.isin(raw, [0, 1]).all():
        raise ValueError("binary labels required")
    return raw.astype(np.int64)


def aligned(labels: ArrayLike, scores: ArrayLike) -> tuple[Labels, Vector]:
    target = binary(labels)
    prob = probabilities(scores)
    if len(target) != len(prob):
        raise ValueError("unequal lengths")
    return target, prob


def ratio(a: int | float, b: int | float) -> float | None:
    return float(a / b) if b else None


@dataclass(frozen=True)
class Counts:
    tn: int
    fp: int
    fn: int
    tp: int

    @classmethod
    def from_arrays(cls, labels: ArrayLike, calls: ArrayLike) -> "Counts":
        y = binary(labels)
        pred = binary(calls)
        if len(y) != len(pred):
            raise ValueError("decision count")
        counts = np.bincount(2 * y + pred, minlength=4)
        return cls(*map(int, counts))

    @property
    def total(self) -> int:
        return self.tn + self.tp + self.fn + self.fp

    @property
    def sensitivity(self) -> float | None:
        return ratio(self.tp, self.tp + self.fn)

    @property
    def specificity(self) -> float | None:
        return ratio(self.tn, self.tn + self.fp)

    @property
    def ppv(self) -> float | None:
        return ratio(self.tp, self.tp + self.fp)

    @property
    def npv(self) -> float | None:
        return ratio(self.tn, self.tn + self.fn)

    def summary(self) -> Summary:
        n = self.total
        return {
            **asdict(self),
            "n": n,
            "sensitivity": self.sensitivity,
            "specificity": self.specificity,
            "ppv": self.ppv,
            "npv": self.npv,
            "prevalence": ratio(self.tp + self.fn, n),
            "referral": ratio(self.tp + self.fp, n),
            "avoided_negative_per_1000": ratio(1000 * self.tn, n),
            "all_deferrals_per_1000": ratio(1000 * (self.tn + self.fn), n),
            "deferred_cancers_per_1000": ratio(1000 * self.fn, n),
            "false_positives_per_1000": ratio(1000 * self.fp, n),
        }

    def transport(self, prevalence: float) -> Summary:
        probabilities([prevalence])
        se, sp = self.sensitivity, self.specificity
        if se is None or sp is None:
            raise ValueError("both classes required")
        tp = prevalence * se
        fn = prevalence * (1 - se)
        tn = (1 - prevalence) * sp
        fp = (1 - prevalence) * (1 - sp)
        return {
            "ppv": ratio(tp, tp + fp),
            "npv": ratio(tn, tn + fn),
            "avoided_negative_per_1000": 1000 * tn,
            "deferred_cancers_per_1000": 1000 * fn,
            "prevalence": prevalence,
        }


def placements(y: Labels, score: Vector) -> tuple[Vector, Vector]:
    pos = score[y == 1]
    neg = score[y == 0]
    if not len(pos) or not len(neg):
        raise ValueError("AUC requires both classes")
    positive = np.sort(pos)
    negative = np.sort(neg)
    wins = (
        np.searchsorted(negative, pos, "left") + np.searchsorted(negative, pos, "right")
    ) / (2 * len(neg))
    losses = (
        np.searchsorted(positive, neg, "left") + np.searchsorted(positive, neg, "right")
    ) / (2 * len(pos))
    return wins, 1 - losses


def auc(labels: ArrayLike, scores: ArrayLike) -> float:
    y, p = aligned(labels, scores)
    return float(placements(y, p)[0].mean())


def interval(estimate: float, se: float, level: float) -> tuple[float, float]:
    if not 0 < level < 1 or se < 0:
        raise ValueError("confidence parameters")
    half = float(stats.norm.ppf((1 + level) / 2)) * se
    return estimate - half, estimate + half


def delong(labels: ArrayLike, scores: ArrayLike, level: float = 0.95) -> Summary:
    y, p = aligned(labels, scores)
    if np.unique(y).size < 2:
        return {"auc": None, "ci": None, "se": None}
    left, right = placements(y, p)
    estimate = float(left.mean())
    if min(len(left), len(right)) < 2:
        return {"auc": estimate, "ci": None, "se": None}
    se = math.sqrt(float(left.var(ddof=1) / len(left) + right.var(ddof=1) / len(right)))
    lo, hi = interval(estimate, se, level)
    return {"auc": estimate, "ci": [max(0.0, lo), min(1.0, hi)], "se": se}


def paired_delong(labels: ArrayLike, first: ArrayLike, second: ArrayLike) -> Summary:
    y, a = aligned(labels, first)
    _, b = aligned(y, second)
    x1, x0 = placements(y, a)
    z1, z0 = placements(y, b)
    d1 = x1 - z1
    d0 = x0 - z0
    delta = float(d1.mean())
    if min(len(d1), len(d0)) < 2:
        return {"difference": delta, "ci": None, "p": None}
    variance = float(d1.var(ddof=1) / len(d1) + d0.var(ddof=1) / len(d0))
    se = math.sqrt(variance)
    pvalue = float(2 * stats.norm.sf(abs(delta) / se)) if se else None
    return {"difference": delta, "ci": interval(delta, se, 0.95), "p": pvalue}


def percentile(values: ArrayLike, level: float = 0.95) -> list[float]:
    samples = vector(values)
    if not 0 < level < 1:
        raise ValueError("confidence level")
    tail = (1 - level) / 2
    return [float(x) for x in np.quantile(samples, [tail, 1 - tail])]


def paired_bootstrap(
    labels: ArrayLike,
    first: ArrayLike,
    second: ArrayLike,
    repeats: int,
    seed: int,
    metric: Callable[[Labels, Vector], float] = auc,
) -> Summary:
    y, a = aligned(labels, first)
    _, b = aligned(y, second)
    if repeats < 2:
        raise ValueError("resamples")
    estimate = metric(y, a) - metric(y, b)
    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(repeats):
        index = rng.integers(0, len(y), len(y))
        subset = y[index]
        if np.unique(subset).size < 2:
            continue
        difference = metric(subset, a[index]) - metric(subset, b[index])
        if math.isfinite(difference):
            differences.append(difference)
    return {
        "estimate": estimate,
        "ci": percentile(differences) if differences else None,
        "valid": len(differences),
        "requested": repeats,
    }


def logistic_fit(labels: ArrayLike, logits: ArrayLike) -> tuple[float, float] | None:
    y = binary(labels)
    x = vector(logits)
    if len(y) != len(x):
        raise ValueError("logit length")
    if len(np.unique(y)) < 2 or np.ptp(x) == 0:
        return None
    if x[y == 1].min() >= x[y == 0].max() or x[y == 0].min() >= x[y == 1].max():
        return None
    design = np.column_stack((np.ones(len(y)), x))

    def objective(beta: Vector) -> tuple[float, Vector]:
        eta = design @ beta
        loss = np.logaddexp(0.0, eta) - y * eta
        gradient = design.T @ (expit(eta) - y)
        return float(loss.mean()), np.asarray(gradient / len(y), dtype=float)

    fit = minimize(objective, np.array([0.0, 1.0]), method="BFGS", jac=True, tol=1e-9)
    if not fit.success and np.linalg.norm(fit.jac) > 1e-6:
        return None
    return float(fit.x[0]), float(fit.x[1])


def calibration(labels: ArrayLike, scores: ArrayLike) -> Summary:
    y, p = aligned(labels, scores)
    clipped = np.clip(p, 1e-8, 1 - 1e-8)
    result = logistic_fit(y, logit(clipped))
    return {
        "intercept": None if result is None else result[0],
        "slope": None if result is None else result[1],
        "brier": float(np.mean((p - y) ** 2)),
        "log_loss": float(-np.mean(y * np.log(clipped) + (1 - y) * np.log1p(-clipped))),
        "observed": float(y.mean()),
        "expected": float(p.mean()),
    }


def reliability(labels: ArrayLike, scores: ArrayLike, bins: int = 10) -> list[Summary]:
    y, p = aligned(labels, scores)
    if bins < 2:
        raise ValueError("bin count")
    membership = np.minimum((p * bins).astype(int), bins - 1)
    result = []
    for i in np.unique(membership):
        mask = membership == i
        successes = int(y[mask].sum())
        size = int(mask.sum())
        bounds = stats.binomtest(successes, size).proportion_ci(method="wilson")
        result.append(
            {
                "lower": float(i / bins),
                "upper": float((i + 1) / bins),
                "n": size,
                "mean": float(p[mask].mean()),
                "observed": successes / size,
                "ci": [float(bounds.low), float(bounds.high)],
            }
        )
    return result


def decision_curve(
    labels: ArrayLike, scores: ArrayLike, thresholds: Sequence[float] | None = None
) -> list[Summary]:
    y, p = aligned(labels, scores)
    grid = thresholds if thresholds is not None else [i / 100 for i in range(5, 46)]
    result = []
    prevalence = float(y.mean())
    for cut in grid:
        if not 0 < cut < 1:
            raise ValueError("decision threshold")
        calls = Counts.from_arrays(y, p >= cut)
        odds = cut / (1 - cut)
        benefit = (calls.tp - calls.fp * odds) / len(y)
        all_benefit = prevalence - (1 - prevalence) * odds
        result.append(
            {
                "threshold": cut,
                "model": benefit,
                "all": all_benefit,
                "none": 0.0,
                "saved_per_100": 100 * (benefit - all_benefit) / odds,
            }
        )
    return result


def discrimination(labels: ArrayLike, scores: ArrayLike) -> Summary:
    y, p = aligned(labels, scores)
    result = delong(y, p)
    result.update(calibration(y, p))
    result["n"] = len(y)
    result["positives"] = int(y.sum())
    if result["auc"] is not None:
        fpr, tpr, thresholds = roc_curve(y, p)
        result["average_precision"] = float(average_precision_score(y, p))
        result["roc"] = [
            {
                "fpr": float(a),
                "tpr": float(b),
                "threshold": float(c) if math.isfinite(c) else None,
            }
            for a, b, c in zip(fpr, tpr, thresholds, strict=True)
        ]
    return result
