from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from scipy import stats
from sklearn.metrics import cohen_kappa_score

from discrimination import Counts, Summary, binary, percentile, ratio
from registry import choice, flag, numerical, read_table, token
from windows import distribution

ARMS = ("unaided", "score", "assisted")
GROUPS = ("specialist", "general")
COLUMNS = (
    "reader",
    "specialty",
    "lesion",
    "arm",
    "period",
    "day",
    "label",
    "referred",
    "seconds",
)
METRICS = ("sensitivity", "specificity", "referral", "seconds")


@dataclass(frozen=True)
class Reading:
    reader: str
    specialty: str
    lesion: str
    arm: str
    period: int
    day: int
    label: int
    referred: bool
    seconds: float

    @classmethod
    def parse(cls, row: dict[str, str]) -> "Reading":
        period = int(choice(row["period"], ("1", "2", "3")))
        day = int(row["day"])
        if day < 0:
            raise ValueError("negative study day")
        return cls(
            token(row["reader"]),
            choice(row["specialty"], GROUPS),
            token(row["lesion"]),
            choice(row["arm"], ARMS),
            period,
            day,
            int(flag(row["label"])),
            flag(row["referred"]),
            numerical(row["seconds"]),
        )


def readings(path: Path) -> list[Reading]:
    return [Reading.parse(row) for row in read_table(path, COLUMNS)]


def validate(rows: Sequence[Reading], strict: bool = True) -> Summary:
    reader_groups: dict[str, str] = {}
    cases: dict[str, int] = {}
    timeline: dict[str, dict[int, str]] = defaultdict(dict)
    days: dict[tuple[str, int], list[int]] = defaultdict(list)
    seen: set[tuple[str, str, str]] = set()
    for row in rows:
        key = (row.reader, row.arm, row.lesion)
        if key in seen:
            raise ValueError("repeated reader arm case")
        seen.add(key)
        if reader_groups.setdefault(row.reader, row.specialty) != row.specialty:
            raise ValueError("reader specialty disagreement")
        if cases.setdefault(row.lesion, row.label) != row.label:
            raise ValueError("reference disagreement")
        if timeline[row.reader].setdefault(row.period, row.arm) != row.arm:
            raise ValueError("two arms in a period")
        days[row.reader, row.period].append(row.day)
    if not seen or len(seen) != len(reader_groups) * len(cases) * len(ARMS):
        raise ValueError("incomplete crossover")
    sequences: Counter[str] = Counter()
    for reader, periods in timeline.items():
        if set(periods.values()) != set(ARMS):
            raise ValueError("incorrect arm order")
        for index in (1, 2):
            gap = min(days[reader, index + 1]) - max(days[reader, index])
            if gap < 28:
                raise ValueError("washout below four weeks")
        order = "-".join(periods[k] for k in (1, 2, 3))
        sequences[order] += 1
    groups = Counter(reader_groups.values())
    labels = Counter(cases.values())
    balanced = all(
        len(set(Counter(t[i] for t in timeline.values()).get(arm, 0) for arm in ARMS))
        == 1
        for i in (1, 2, 3)
    )
    if min(labels[0], labels[1]) == 0:
        raise ValueError("both references required")
    if strict:
        if any(groups[g] != 12 for g in GROUPS):
            raise ValueError("reader group size")
        if labels[0] != 60 or labels[1] != 60:
            raise ValueError("reader cases")
        if not balanced:
            raise ValueError("period imbalance")
    return {
        "readers": len(reader_groups),
        "case_count": len(cases),
        "malignant": labels[1],
        "specialties": dict(groups),
        "orders": dict(sequences),
        "balanced_periods": balanced,
    }


def arm_summary(rows: Sequence[Reading]) -> Summary:
    calls = Counts.from_arrays([r.label for r in rows], [r.referred for r in rows])
    elapsed = distribution(r.seconds for r in rows)
    return {
        **calls.summary(),
        "seconds": elapsed["median"],
        "time_distribution": elapsed,
    }


def paired_changes(
    rows: Sequence[Reading], first: str, second: str, repeats: int, seed: int
) -> Summary:
    choice(first, ARMS)
    choice(second, ARMS)
    if first == second or repeats < 2:
        raise ValueError("comparison settings")
    grouped: dict[tuple[str, str], list[Reading]] = defaultdict(list)
    for row in rows:
        grouped[row.reader, row.arm].append(row)
    readers = sorted({x.reader for x in rows})
    effects = []
    for reader in readers:
        arm1 = grouped[reader, first]
        arm2 = grouped[reader, second]
        if {x.lesion for x in arm1} != {x.lesion for x in arm2}:
            raise ValueError("unpaired cases")
        a = arm_summary(arm1)
        b = arm_summary(arm2)
        effects.append([a[m] - b[m] for m in METRICS])
    data = np.array(effects)
    rng = np.random.default_rng(seed)
    bootstrap = rng.integers(0, len(data), (repeats, len(data)))
    samples = data[bootstrap].mean(axis=1)
    output: Summary = {}
    for i, m in enumerate(METRICS):
        values = data[:, i]
        output[m] = {
            "mean_change": float(values.mean()),
            "ci": percentile(samples[:, i]),
            "improved": (
                int(np.sum(values < 0 if m == "seconds" else values > 0))
                if m != "referral"
                else None
            ),
            "unchanged": int(np.sum(values == 0)),
        }
    output["sensitivity_margin_met"] = output["sensitivity"]["mean_change"] >= 0.03
    return output


def transitions(rows: Iterable[Reading], first: str, second: str) -> Summary:
    matched: dict[tuple[str, str], dict[str, Reading]] = defaultdict(dict)
    for row in rows:
        matched[row.reader, row.lesion][row.arm] = row
    tables: Summary = {}
    for label, name in enumerate(("inflammatory", "malignant")):
        subset = [pair for pair in matched.values() if pair[first].label == label]
        gained = sum(
            pair[first].referred and not pair[second].referred for pair in subset
        )
        lost = sum(
            pair[second].referred and not pair[first].referred for pair in subset
        )
        tables[name] = {
            "n": len(subset),
            "additional_referrals": gained,
            "withdrawn_referrals": lost,
            "net_fraction": ratio(gained - lost, len(subset)),
        }
    return tables


def reader_report(
    rows: Sequence[Reading], repeats: int, seed: int, strict: bool = True
) -> Summary:
    design = validate(rows, strict)
    result: Summary = {"design": design}
    for group in ("all", *GROUPS):
        part = [x for x in rows if group == "all" or x.specialty == group]
        if not part:
            continue
        arms = {arm: arm_summary([x for x in part if x.arm == arm]) for arm in ARMS}
        effects = {}
        for a, b in (
            ("assisted", "unaided"),
            ("score", "unaided"),
            ("assisted", "score"),
        ):
            effects[a + "_vs_" + b] = {
                "effects": paired_changes(part, a, b, repeats, seed),
                "transitions": transitions(part, a, b),
            }
        result[group] = {"arms": arms, "contrasts": effects}
    return result


def agreement(first: Sequence[int], second: Sequence[int]) -> Summary:
    a = binary(first)
    b = binary(second)
    if len(a) != len(b):
        raise ValueError("review count")
    exact = float(np.mean(a == b))
    discordant = int(np.sum(a != b))
    ci = stats.binomtest(len(a) - discordant, len(a)).proportion_ci()
    kappa = (
        None
        if len(np.unique(np.concatenate((a, b)))) < 2
        else float(cohen_kappa_score(a, b))
    )
    return {
        "n": len(a),
        "exact": exact,
        "kappa": kappa,
        "disagreements": discordant,
        "agreement_ci": [float(ci.low), float(ci.high)],
    }


def reread(path: Path) -> Summary:
    table = list(read_table(path, ("lesion", "first", "second")))
    if len({token(x["lesion"]) for x in table}) != len(table):
        raise ValueError("repeated reread")
    return agreement(
        [int(flag(x["first"])) for x in table], [int(flag(x["second"])) for x in table]
    )
