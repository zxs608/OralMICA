from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Callable, Iterable, Sequence

import numpy as np

from discrimination import Counts, Summary, calibration, delong, percentile, ratio
from registry import LABELS, Record, choice, flag, numerical, read_table, token

WINDOWS = ("silent", "visible")
ACTIONS = ("defer", "biopsy", "urgent")
EVENT_COLUMNS = (
    "event",
    "window",
    "site",
    "month",
    "sequence",
    "label",
    "scored",
    "cause",
    "probability",
    "band",
    "abstention",
    "alert",
    "already_ordered",
    "latency_seconds",
    "opened_seconds",
    "decision_seconds",
    "read_seconds",
    "initial",
    "final",
    "tissue",
    "review_days",
    "biopsy_days",
    "stage_changed",
)


def optional_number(row: Record, key: str) -> float | None:
    value = row[key]
    return numerical(value) if value else None


def positive_integer(value: str) -> int:
    result = int(value)
    if result <= 0:
        raise ValueError("positive index required")
    return result


@dataclass(frozen=True)
class Encounter:
    event: str
    window: str
    site: str
    month: int
    sequence: int
    label: int
    scored: bool
    cause: str
    probability: float | None
    band: str
    abstention: str
    alert: bool
    already_ordered: bool
    latency: float | None
    opened: float | None
    decision: float | None
    reading: float | None
    initial: str
    final: str
    tissue: bool
    review: float | None
    biopsy: float | None
    stage_changed: bool | None

    @classmethod
    def parse(cls, row: Record) -> "Encounter":
        record = cls(
            token(row["event"]),
            choice(row["window"], WINDOWS),
            token(row["site"]),
            positive_integer(row["month"]),
            positive_integer(row["sequence"]),
            LABELS.index(row["label"]),
            flag(row["scored"]),
            token(row["cause"]) if row["cause"] else "",
            optional_number(row, "probability"),
            row["band"],
            token(row["abstention"]) if row["abstention"] else "",
            flag(row["alert"]),
            flag(row["already_ordered"]),
            optional_number(row, "latency_seconds"),
            optional_number(row, "opened_seconds"),
            optional_number(row, "decision_seconds"),
            optional_number(row, "read_seconds"),
            row["initial"],
            row["final"],
            flag(row["tissue"]),
            optional_number(row, "review_days"),
            optional_number(row, "biopsy_days"),
            flag(row["stage_changed"]) if row["stage_changed"] else None,
        )
        record.validate()
        return record

    def validate(self) -> None:
        if self.month > (7 if self.window == "silent" else 4):
            raise ValueError("window month")
        if self.scored:
            choice(self.band, ACTIONS)
            if self.cause or self.latency is None:
                raise ValueError("invalid score log")
            if self.abstention and self.band != "biopsy":
                raise ValueError("abstention route")
            if self.probability is None and not self.abstention:
                raise ValueError("missing score")
            if self.probability is not None and self.probability > 1:
                raise ValueError("score range")
        elif (
            not self.cause
            or self.band
            or self.alert
            or self.abstention
            or any(
                v is not None
                for v in (self.probability, self.latency, self.opened, self.reading)
            )
        ):
            raise ValueError("invalid uncovered record")
        if self.window == "silent" and (
            self.opened is not None or self.reading is not None
        ):
            raise ValueError("visible score in silent window")
        if (
            self.opened is not None
            and self.latency is not None
            and self.opened < self.latency
        ):
            raise ValueError("opening before upload completed")
        if self.reading is not None and self.opened is None:
            raise ValueError("reading without opening")
        if self.initial:
            choice(self.initial, ACTIONS)
        if self.final:
            choice(self.final, ACTIONS)
        if bool(self.final) != (self.decision is not None):
            raise ValueError("decision timing")
        if self.biopsy is not None and not self.tissue:
            raise ValueError("biopsy without tissue")
        if self.stage_changed is not None and self.label != 1:
            raise ValueError("stage on nonmalignant case")

    @property
    def binary(self) -> bool:
        return self.label != 2

    @property
    def delay(self) -> float | None:
        return None if self.decision is None else self.decision / 86400

    @property
    def interpretable(self) -> bool:
        return self.scored and self.binary and self.probability is not None


def load_events(path: Path) -> list[Encounter]:
    events = []
    identifiers: set[str] = set()
    indices: set[tuple[str, str, int]] = set()
    for row in read_table(path, EVENT_COLUMNS):
        record = Encounter.parse(row)
        index = record.window, record.site, record.sequence
        if record.event in identifiers or index in indices:
            raise ValueError("duplicate encounter")
        identifiers.add(record.event)
        indices.add(index)
        events.append(record)
    if not events:
        raise ValueError("empty log")
    events.sort(key=lambda x: (x.window, x.site, x.sequence))
    for part in partition(events, lambda x: (x.window, x.site)).values():
        if any(b.month < a.month for a, b in zip(part, part[1:], strict=False)):
            raise ValueError("nonchronological window")
    return events


def partition(
    events: Sequence[Encounter], key: Callable[[Encounter], object]
) -> dict[object, list[Encounter]]:
    result: dict[object, list[Encounter]] = defaultdict(list)
    for event in events:
        result[key(event)].append(event)
    return result


def observed(values: Iterable[float | None]) -> list[float]:
    return [float(x) for x in values if x is not None]


def distribution(values: Iterable[float | None]) -> Summary:
    data = observed(values)
    if not data:
        return {"n": 0, "median": None, "quartiles": None}
    return {
        "n": len(data),
        "median": median(data),
        "quartiles": np.quantile(data, [0.25, 0.75]).tolist(),
    }


def timing(events: Sequence[Encounter]) -> Summary:
    reached = [x for x in events if x.scored]
    latency = observed(x.latency for x in reached)
    read = [x for x in reached if x.opened is not None]
    paired = [x for x in read if x.decision is not None]
    early = sum(
        1
        for x in paired
        if x.decision is not None and x.opened is not None and x.opened < x.decision
    )
    return {
        "coverage": ratio(len(reached), len(events)),
        "uncovered_causes": dict(Counter(x.cause for x in events if not x.scored)),
        "latency_seconds": distribution(latency),
        "within_five_seconds": ratio(sum(x <= 5 for x in latency), len(latency)),
        "decision_days": distribution(x.delay for x in events),
        "read_seconds": distribution(x.reading for x in read),
        "opened": len(read),
        "opening_rate": ratio(len(read), len(reached)),
        "before_decision": ratio(early, len(paired)),
        "missing_decision": sum(x.decision is None for x in events),
    }


def burden(events: Sequence[Encounter]) -> Summary:
    scored = [x for x in events if x.scored]
    alerts = [x for x in scored if x.alert]
    abstained = [x for x in scored if x.abstention]
    duplicates = sum(x.already_ordered for x in alerts)
    paired = [x for x in scored if x.initial and x.final]
    known = [x for x in scored if x.final]
    tissue = [x for x in events if x.tissue]
    positive = sum(x.label == 1 for x in tissue)
    return {
        "scored": len(scored),
        "alerts": len(alerts),
        "alerts_per_100": ratio(100 * len(alerts), len(scored)),
        "duplicate_share": ratio(duplicates, len(alerts)),
        "new_alerts": len(alerts) - duplicates,
        "abstention": ratio(len(abstained), len(scored)),
        "abstention_causes": dict(Counter(x.abstention for x in abstained)),
        "bands": dict(Counter(x.band for x in scored)),
        "changed": ratio(sum(x.initial != x.final for x in paired), len(paired)),
        "agreement": ratio(sum(x.final == x.band for x in known), len(known)),
        "biopsies": len(tissue),
        "confirmed": positive,
        "yield": ratio(positive, len(tissue)),
    }


def safety(events: Sequence[Encounter]) -> Summary:
    binary = [x for x in events if x.scored and x.binary]
    deferrals = [x for x in events if x.band == "defer"]
    cancers = [x for x in deferrals if x.label == 1]
    reviewed = [x for x in deferrals if x.review is not None and x.review <= 14]
    confirmed = [x for x in cancers if x.biopsy is not None]
    metrics = (
        Counts.from_arrays(
            [x.label for x in binary], [x.band != "defer" for x in binary]
        ).summary()
        if binary
        else {}
    )
    return {
        "binary": metrics,
        "deferred": len(deferrals),
        "deferred_cancers": len(cancers),
        "reviewed_by_day_14": len(reviewed),
        "review_fraction": ratio(len(reviewed), len(deferrals)),
        "review_days": distribution(x.review for x in deferrals),
        "deferred_dysplasia": sum(x.label == 2 for x in deferrals),
        "cancer_biopsy_days": distribution(x.biopsy for x in confirmed),
        "within_three_weeks": sum(
            x.biopsy is not None and x.biopsy <= 21 for x in cancers
        ),
        "stage_changes": sum(x.stage_changed is True for x in cancers),
        "stage_unknown": sum(x.stage_changed is None for x in cancers),
        "unconfirmed": len(cancers) - len(confirmed),
        "cancers_per_100_deferrals": ratio(100 * len(cancers), len(deferrals)),
    }


def performance(events: Sequence[Encounter]) -> Summary:
    rows = [x for x in events if x.interpretable]
    if not rows:
        return {"n": 0, "slope": None, "auc": None}
    y = [x.label for x in rows]
    p = observed(x.probability for x in rows)
    return {"n": len(rows), **calibration(y, p), **delong(y, p)}


def monthly(events: Sequence[Encounter]) -> list[Summary]:
    result = []
    for month, rows in sorted(
        partition(events, lambda x: x.month).items(), key=lambda pair: str(pair[0])
    ):
        flags = burden(rows)
        metrics = safety(rows)["binary"]
        score = performance(rows)
        result.append(
            {
                "month": month,
                "eligible": len(rows),
                "encounters": flags["scored"],
                "sensitivity": metrics.get("sensitivity"),
                "slope": score["slope"],
                "auc": score["auc"],
                "alerts_per_100": flags["alerts_per_100"],
                "abstention": flags["abstention"],
                "decision_days": distribution(x.delay for x in rows),
            }
        )
    return result


def rolling_slopes(events: Sequence[Encounter], length: int = 200) -> Summary:
    if length < 2:
        raise ValueError("rolling length")
    available = [x for x in events if x.interpretable]
    values: list[float] = []
    signals = []
    for stop in range(length, len(available) + 1):
        rows = available[stop - length : stop]
        slope = calibration(
            [x.label for x in rows], observed(x.probability for x in rows)
        )["slope"]
        if slope is None:
            continue
        values.append(slope)
        if slope < 0.85 or slope > 1.15:
            signals.append(stop)
    return {
        "window": length,
        "windows": max(0, len(available) - length + 1),
        "estimated": len(values),
        "minimum": min(values, default=None),
        "maximum": max(values, default=None),
        "outside": signals,
    }


def rolling_deferrals(events: Sequence[Encounter], length: int = 100) -> Summary:
    if length < 1:
        raise ValueError("rolling deferral length")
    subset = [x for x in events if x.band == "defer"]
    cumulative = np.cumsum([0] + [int(x.label == 1) for x in subset])
    totals = cumulative[length:] - cumulative[:-length]
    counts = totals * 100 > length * 2
    complete = all(x.review is not None and x.review <= 14 for x in subset)
    return {
        "n": len(subset),
        "complete_review": complete,
        "windows": len(totals),
        "worst": int(totals.max()) if len(totals) else None,
        "exceedances": int(counts.sum()),
        "criterion": bool(not counts.any()) if len(totals) and complete else None,
    }


def criteria(events: Sequence[Encounter]) -> Summary:
    times = timing(events)
    latency = times["latency_seconds"]["median"]
    operating = safety(events)["binary"]
    se = operating.get("sensitivity")
    npv = operating.get("npv")
    coverage = times["coverage"]
    return {
        "primary": None if se is None or npv is None else se >= 0.90 and npv >= 0.98,
        "latency": None if latency is None else latency <= 5,
        "coverage": None if coverage is None else coverage >= 0.85,
        "deferrals": rolling_deferrals(events),
    }


def window_report(events: Sequence[Encounter]) -> Summary:
    if not events or len({x.window for x in events}) != 1:
        raise ValueError("one window required")
    by_site: Summary = {}
    for name, rows in partition(events, lambda x: x.site).items():
        group = sorted(rows, key=lambda x: x.sequence)
        by_site[str(name)] = {
            "performance": performance(group),
            "monthly": monthly(group),
            "calibration_trigger": rolling_slopes(group),
            "criteria": criteria(group),
        }
    return {
        "eligible": len(events),
        "timing": timing(events),
        "burden": burden(events),
        "safety": safety(events),
        "performance": performance(events),
        "monthly": monthly(events),
        "sites": by_site,
    }


def change(
    before: Sequence[Encounter], after: Sequence[Encounter], repeats: int, seed: int
) -> Summary:
    first = np.array(observed(x.delay for x in before))
    second = np.array(observed(x.delay for x in after))
    if not first.size or not second.size or repeats < 2:
        raise ValueError("insufficient observation times")
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(repeats):
        a = rng.choice(first, len(first), replace=True)
        b = rng.choice(second, len(second), replace=True)
        deltas.append(float(np.median(a) - np.median(b)))
    old = burden(before)["yield"]
    new = burden(after)["yield"]
    improvement = new - old if old is not None and new is not None else None
    return {
        "median_reduction_days": float(np.median(first) - np.median(second)),
        "independent_interval": percentile(deltas),
        "yield_difference": improvement,
        "yield_margin_met": improvement >= 0.05 if improvement is not None else None,
    }


def analyse_events(path: Path, repeats: int, seed: int) -> Summary:
    events = load_events(path)
    groups = partition(events, lambda x: x.window)
    reports = {str(key): window_report(items) for key, items in groups.items()}
    if len(groups) == 2:
        reports["change"] = change(groups["silent"], groups["visible"], repeats, seed)
    return reports
