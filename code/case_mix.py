import random
from collections import Counter, defaultdict
from math import sqrt
from pathlib import Path
from typing import Sequence

from discrimination import Counts, Summary, delong, probabilities, ratio
from evaluation import Sample, exclusions, individual_fields
from registry import (
    DEVELOPMENT,
    FIELDS,
    LABELS,
    LEVELS,
    RESERVED,
    Lesion,
    Registry,
    choice,
    flag,
    numerical,
    read_table,
    token,
)
from windows import Encounter, distribution


def standardized(a: float, b: float) -> float | None:
    probabilities([a, b])
    scale = sqrt((a * (1 - a) + b * (1 - b)) / 2)
    if a == b:
        return 0.0
    return ratio(a - b, scale)


def prevalence(items: Sequence[Lesion], field: str, value: str) -> Summary:
    known = [x for x in items if x.group(field) != "unknown"]
    n = sum(x.group(field) == value for x in known)
    return {
        "numerator": n,
        "observed": len(known),
        "prevalence": ratio(n, len(known)),
        "missing": len(items) - len(known),
    }


def describe(items: Sequence[Lesion]) -> Summary:
    if not items or any(x.label < 0 for x in items):
        raise ValueError("labelled cohort required")
    labels = Counter(LABELS[x.label] for x in items)
    categorical: Summary = {}
    for name, levels in LEVELS.items():
        categorical[name] = {level: prevalence(items, name, level) for level in levels}
    age = distribution(float(x.answers[0]) for x in items if x.answers[0])
    duration = distribution(float(x.answers[3]) for x in items if x.answers[3])
    by_label: Summary = {}
    for i, label in enumerate(LABELS):
        values = [float(x.answers[3]) for x in items if x.label == i and x.answers[3]]
        by_label[label] = {
            **distribution(values),
            "over_four_weeks": ratio(sum(v > 28 for v in values), len(values)),
        }
    exposure = [x for x in items if x.answers[7]]
    return {
        "n": len(items),
        "reference_counts": dict(labels),
        "shares": {k: labels[k] / len(items) for k in LABELS},
        "age": age,
        "duration": duration,
        "duration_by_reference": by_label,
        "categorical": categorical,
        "betel": prevalence(items, "betel", "yes"),
        "tobacco": ratio(
            sum(x.answers[7] in ("tobacco", "both") for x in exposure), len(exposure)
        ),
        "incomplete": sum(not x.complete for x in items),
        "missing_by_field": {
            key: sum(not x.answers[i] for x in items) for i, key in enumerate(FIELDS)
        },
        "eligibility": exclusions(items),
        "single_field_auc": individual_fields(items),
    }


def balance_table(items: Sequence[Lesion]) -> Summary:
    sites: dict[str, list[Lesion]] = defaultdict(list)
    for row in items:
        sites[row.site].append(row)
    result: Summary = {}
    for key, values in LEVELS.items():
        for level in values:
            shares = {
                s: prevalence(rows, key, level)["prevalence"]
                for s, rows in sites.items()
            }
            diffs = {}
            for a in sorted(shares):
                for b in sorted(shares):
                    if a >= b or shares[a] is None or shares[b] is None:
                        continue
                    diffs[a + "-" + b] = standardized(shares[a], shares[b])
            result[key + "_" + level] = {"fractions": shares, "standardized": diffs}
    return result


def baseline(registry: Registry) -> Summary:
    items = [
        x for x in registry.rows if x.cohort in ("development", "internal", "held")
    ]
    if not items:
        raise ValueError("missing retrospective cohort")
    groups = sorted({x.site for x in items})
    sites = {site: describe([x for x in items if x.site == site]) for site in groups}
    return {
        "overall": describe(items),
        "sites": sites,
        "imbalance": balance_table(items),
    }


SCREEN = (
    "lesion",
    "site",
    "treated",
    "recurrence",
    "photographed",
    "days",
    "documented",
    "confirmed",
)


def screening(path: Path, registry: Registry) -> Summary:
    seen = set()
    retained = set()
    reasons: Counter[str] = Counter()
    by_site: dict[str, Counter[str]] = defaultdict(Counter)
    for row in read_table(path, SCREEN):
        code = token(row["lesion"])
        if code in seen:
            raise ValueError("duplicate screened lesion")
        seen.add(code)
        site = choice(row["site"], DEVELOPMENT | RESERVED)
        if flag(row["treated"]):
            reason = "treated"
        elif flag(row["recurrence"]):
            reason = "recurrence"
        elif not flag(row["photographed"]):
            reason = "absent_photo"
        elif numerical(row["days"]) < 7:
            reason = "short_duration"
        elif not flag(row["documented"]):
            reason = "no_questionnaire"
        elif not flag(row["confirmed"]):
            reason = "unconfirmed"
        else:
            reason = "retained"
            retained.add(code)
            if code not in registry.by_id or registry.by_id[code].site != site:
                raise ValueError("unmatched retained record")
        reasons[reason] += 1
        by_site[site][reason] += 1
    expected = {
        x.lesion
        for x in registry.rows
        if x.cohort in ("development", "internal", "held")
    }
    if retained != expected:
        raise ValueError("screening flow disagrees with registry")
    return {
        "screened": len(seen),
        "excluded": len(seen) - len(retained),
        "distribution": dict(reasons),
        "sites": dict(by_site),
    }


def audit_sample(
    events: Sequence[Encounter], seed: int, n: int = 40
) -> list[Encounter]:
    if n < 1:
        raise ValueError("sample size")
    missed = [x for x in events if x.band == "defer" and x.label == 1]
    negative = [
        x
        for x in events
        if x.tissue and x.label == 0 and x.band in ("biopsy", "urgent")
    ]
    if len(negative) < n:
        raise ValueError("insufficient negative biopsies")
    chosen = random.Random(seed).sample(sorted(negative, key=lambda x: x.event), n)
    return missed + chosen


def review_table(
    events: Sequence[Encounter], path: Path, seed: int, n: int = 40
) -> Summary:
    chosen = audit_sample(events, seed, n)
    expected = {x.event: x for x in chosen}
    seen = set()
    reasons: Counter[str] = Counter()
    disputed = 0
    for row in read_table(path, ("event", "first", "second", "consensus", "blinded")):
        code = token(row["event"])
        if code not in expected or code in seen:
            raise ValueError("unexpected error review")
        if not flag(row["blinded"]):
            raise ValueError("unblinded review")
        first, second = token(row["first"]), token(row["second"])
        final = token(row["consensus"])
        if first != second:
            disputed += 1
        elif final != first:
            raise ValueError("inconsistent adjudication")
        reasons[final] += 1
        seen.add(code)
    if seen != set(expected):
        raise ValueError("missing error review")
    return {
        "negative_biopsies": n,
        "deferred_malignant": len(chosen) - n,
        "disputed": disputed,
        "consensus": dict(reasons),
    }


def stratified(sample: Sample, thresholds: dict[str, float], upper: float) -> Summary:
    groups = sample.groups("skin")
    if any(name not in thresholds for name in groups):
        raise ValueError("missing skin group threshold")
    selected = []
    labels = []
    details: Summary = {}
    for name, subset in groups.items():
        cut = thresholds[name]
        if not 0 < cut < upper:
            raise ValueError("invalid lower cut")
        defer = (subset.scores < cut) & (subset.negative == 1) & (subset.positive == 0)
        calls = ~defer
        selected.extend(calls.tolist())
        labels.extend(subset.labels.tolist())
        details[name] = {
            "cut": cut,
            **Counts.from_arrays(subset.labels, calls).summary(),
            **delong(subset.labels, subset.scores),
        }
    rates = [
        row["sensitivity"] for row in details.values() if row["sensitivity"] is not None
    ]
    return {
        "operating": Counts.from_arrays(labels, selected).summary(),
        "groups": details,
        "gap": max(rates) - min(rates) if len(rates) > 1 else None,
    }


def disparity(sample: Sample, lower: float, upper: float, path: Path) -> Summary:
    cuts: dict[str, float] = {}
    for row in read_table(path, ("skin", "lower")):
        name = token(row["skin"])
        if name in cuts:
            raise ValueError("duplicate skin threshold")
        cuts[name] = numerical(row["lower"], 0, upper)
    before = stratified(sample, dict.fromkeys(cuts, lower), upper)
    after = stratified(sample, cuts, upper)
    changes: Summary = {}
    for key in ("sensitivity", "specificity", "ppv", "npv"):
        a = before["operating"][key]
        b = after["operating"][key]
        changes[key] = None if a is None or b is None else b - a
    if before["gap"] is not None and after["gap"] is not None:
        changes["gap_reduction"] = before["gap"] - after["gap"]
    return {"fixed": before, "stratified": after, "change": changes}
