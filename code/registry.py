import csv
import hashlib
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator, Sequence

from protocol import digest
from release import Embeddings, Vector, file_set

FIELDS = (
    "age",
    "sex",
    "subsite",
    "duration",
    "change",
    "pain",
    "induration",
    "exposure",
    "previous",
)
LEVELS = {
    "sex": ("female", "male", "other"),
    "subsite": ("tongue", "buccal", "labial", "gingiva", "floor", "palate", "other"),
    "change": ("smaller", "stable", "larger"),
    "pain": ("no", "yes"),
    "induration": ("no", "yes"),
    "exposure": ("neither", "tobacco", "betel", "both"),
    "previous": ("no", "yes"),
}
LABELS = ("inflammatory", "malignant", "dysplasia")
DEVELOPMENT = frozenset("ABCD")
RESERVED = frozenset("EF")
TARGETS = ("internal", "held", "external", "silent", "visible")
ROLES = ("fit", "support", "scale", "calibration", "test", "unlabelled")
SIZES = {
    "development": 2776,
    "internal": 694,
    "held": 748,
    "external": 918,
    "silent": 1102,
    "visible": 618,
    "pretraining": 46120,
}
COLUMNS = (
    "lesion",
    "patient",
    "site",
    "cohort",
    "role",
    "photo",
    "quality",
    "label",
    "reference",
    "treated",
    "recurrence",
    "days",
    "resolved",
    "cancer_free",
    "agreement",
    "skin",
    "age_band",
    "device",
    *FIELDS,
)
Record = dict[str, str]


def read_table(path: Path, columns: Sequence[str]) -> Iterator[Record]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        names = reader.fieldnames or []
        if len(names) != len(set(names)) or set(names) != set(columns):
            raise ValueError("unexpected table schema")
        for index, row in enumerate(reader, 2):
            if None in row or None in row.values():
                raise ValueError(f"row width at {index}")
            yield {k: v.strip() for k, v in row.items()}


def token(value: str) -> str:
    if not re.fullmatch("[A-Za-z0-9_-]{1,48}", value):
        raise ValueError("invalid study code")
    return value


def choice(value: str, allowed: Iterable[str]) -> str:
    if value not in allowed:
        raise ValueError("category outside dictionary")
    return value


def numerical(value: str, low: float = 0.0, high: float = math.inf) -> float:
    result = float(value)
    if not math.isfinite(result) or not low <= result <= high:
        raise ValueError("measurement outside bounds")
    return result


def flag(value: str) -> bool:
    return choice(value, ("0", "1")) == "1"


def photo_path(root: Path, name: str) -> Path:
    if not name or Path(name).is_absolute() or ".." in Path(name).parts:
        raise ValueError("relative photo required")
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError("photo outside collection or absent")
    if path.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"):
        raise ValueError("image format")
    return path


def history(row: Record) -> tuple[str, ...]:
    for name in FIELDS:
        value = row[name]
        if not value:
            continue
        if name in LEVELS:
            choice(value, LEVELS[name])
        elif name == "age":
            numerical(value, 0, 125)
        elif numerical(value) != numerical(row["days"]):
            raise ValueError("duration inconsistency")
    return tuple(row[k] for k in FIELDS)


def reference(row: Record) -> int:
    label = LABELS.index(row["label"])
    if row["reference"] == "histology":
        return label
    if row["reference"] != "resolution" or label != 0:
        raise ValueError("invalid endpoint")
    if not all(flag(row[k]) for k in ("resolved", "cancer_free", "agreement")):
        raise ValueError("unconfirmed resolution")
    return label


def check_partition(site: str, cohort: str, role: str) -> None:
    choice(cohort, SIZES)
    choice(role, ROLES)
    if cohort == "pretraining":
        choice(site, DEVELOPMENT | RESERVED)
        choice(role, ["unlabelled"])
        return
    if cohort in ("development", "internal"):
        choice(site, DEVELOPMENT)
    if cohort == "held":
        choice(site, RESERVED)
    if cohort == "external" and site in DEVELOPMENT | RESERVED:
        raise ValueError("external site overlap")
    if cohort == "development":
        choice(role, ("fit", "scale", "support", "calibration"))
    else:
        choice(role, ("support", "calibration", "test"))


@dataclass(frozen=True)
class Lesion:
    lesion: str
    patient: str
    site: str
    cohort: str
    role: str
    photo: Path | None
    quality: bool
    label: int
    answers: tuple[str, ...]
    skin: str
    age_band: str
    device: str
    embedding: Vector | None = field(default=None, repr=False, compare=False)

    def image_path(self) -> Path:
        if self.photo is None:
            raise ValueError("raw image unavailable")
        return self.photo

    @property
    def complete(self) -> bool:
        return all(self.answers)

    @property
    def binary(self) -> bool:
        return self.label in (0, 1)

    @property
    def trainable(self) -> bool:
        return self.binary and self.quality and self.complete

    @property
    def betel(self) -> str:
        value = self.answers[FIELDS.index("exposure")]
        if not value:
            return "unknown"
        return "yes" if value in ("betel", "both") else "no"

    def group(self, key: str) -> str:
        if key in FIELDS:
            return self.answers[FIELDS.index(key)] or "unknown"
        if key == "betel":
            return self.betel
        return {
            "skin": self.skin,
            "age_band": self.age_band,
            "device": self.device,
            "site": self.site,
        }[key] or "unknown"


def parse(row: Record, root: Path, features: Embeddings | None = None) -> Lesion:
    lesion, patient, site = (token(row[k]) for k in ("lesion", "patient", "site"))
    cohort, role = row["cohort"], row["role"]
    check_partition(site, cohort, role)
    quality = flag(row["quality"])
    image = None
    vector = None
    if features is None:
        image = photo_path(root, row["photo"])
    else:
        if role == "unlabelled":
            raise ValueError("pretraining requires raw images")
        vector = features.get(lesion)
        if vector is None and quality:
            raise ValueError("missing embedding for accepted image")
    if role == "unlabelled":
        if row["label"] or row["reference"]:
            raise ValueError("labels in pretraining pool")
        return Lesion(
            lesion,
            patient,
            site,
            cohort,
            role,
            image,
            quality,
            -1,
            ("",) * 9,
            "",
            "",
            "",
        )
    if flag(row["treated"]) or flag(row["recurrence"]) or numerical(row["days"]) < 7:
        raise ValueError("ineligible lesion in analytic file")
    for k in ("skin", "age_band", "device"):
        if row[k]:
            token(row[k])
    return Lesion(
        lesion,
        patient,
        site,
        cohort,
        role,
        image,
        quality,
        reference(row),
        history(row),
        row["skin"],
        row["age_band"],
        row["device"],
        vector,
    )


def keyed_table(path: Path, columns: Sequence[str]) -> dict[str, Record]:
    rows = {}
    for row in read_table(path, columns):
        key = token(row["lesion"])
        if key in rows:
            raise ValueError("duplicate lesion key in " + path.name)
        rows[key] = row
    return rows


def joined_records(files: dict[str, Path], features: Embeddings) -> Iterator[Record]:
    fields = tuple(
        key for key in COLUMNS if key not in (*FIELDS, "photo", "cohort", "role")
    )
    clinical = keyed_table(files["lesions.csv"], fields)
    history_rows = keyed_table(files["history.csv"], ("lesion", *FIELDS))
    partitions = keyed_table(files["splits.csv"], ("lesion", "cohort", "role"))
    if clinical.keys() != history_rows.keys() or clinical.keys() != partitions.keys():
        raise ValueError("inconsistent lesion sets across tables")
    if features.lookup.keys() - clinical.keys():
        raise ValueError("unmatched feature index")
    for key in sorted(clinical):
        yield {**clinical[key], **history_rows[key], **partitions[key]}


class Registry:
    def __init__(self, source: Path) -> None:
        self.rows: list[Lesion] = []
        self.by_id: dict[str, Lesion] = {}
        owners: dict[str, tuple[str, str, str]] = {}
        photos: set[str] = set()
        features = None
        self.embedding_width: int | None = None
        if source.is_dir():
            files, signature = file_set(source)
            features = Embeddings(files["embeddings.npz"])
            self.embedding_width = features.width
            records = joined_records(files, features)
        else:
            signature = digest(source)
            records = read_table(source, COLUMNS)
        fingerprint = hashlib.sha256(signature.encode())
        for index, record in enumerate(records, 2):
            try:
                item = parse(record, source.parent, features)
            except ValueError as exc:
                raise ValueError(f"row {index} rejected") from exc
            if item.lesion in self.by_id:
                raise ValueError("duplicate lesion")
            slot = (item.site, item.cohort, item.role)
            if owners.setdefault(item.patient, slot) != slot:
                raise ValueError("patient leakage")
            if features is None:
                key = digest(item.image_path())
            elif item.embedding is not None:
                key = hashlib.sha256(item.embedding.tobytes()).hexdigest()
            else:
                key = ""

            if key and key in photos:
                raise ValueError("duplicate visual input")
            photos.add(key)
            fingerprint.update(key.encode())
            self.by_id[item.lesion] = item
            self.rows.append(item)
        if not self.rows:
            raise ValueError("empty registry")
        self.fingerprint = fingerprint.hexdigest()

    def select(
        self, role: str, site: str | None = None, cohort: str | None = None
    ) -> list[Lesion]:
        choice(role, ROLES)
        return [
            r
            for r in self.rows
            if r.role == role
            and (site is None or r.site == site)
            and (cohort is None or r.cohort == cohort)
        ]

    def pool(self, role: str, site: str, cohort: str) -> list[Lesion]:
        if role not in ("support", "calibration"):
            raise ValueError("unknown adaptation role")
        local = self.select(role, site, cohort)
        if local:
            return local
        if site in DEVELOPMENT:
            return self.select(role, site, "development")
        if site in RESERVED and cohort in ("silent", "visible"):
            return self.select(role, site, "held")
        return []

    def cohort_checks(self) -> dict[str, object]:
        reference_sites = {
            "development": 4,
            "internal": 4,
            "held": 2,
            "external": 2,
            "silent": 3,
            "visible": 2,
        }
        expected = {"retrospective": 4218, "external": 918, "prospective": 1720}
        populations = {
            "retrospective": ("development", "internal", "held"),
            "external": ("external",),
            "prospective": ("silent", "visible"),
        }
        site_counts = {}
        totals = {}
        for name, cohorts in populations.items():
            rows = [x for x in self.rows if x.cohort in cohorts]
            totals[name] = {
                "observed": len(rows),
                "reported": expected[name],
                "difference": len(rows) - expected[name],
                "labels": dict(Counter(LABELS[x.label] for x in rows)),
            }
        for cohort, reported in reference_sites.items():
            rows = [x for x in self.rows if x.cohort == cohort]
            sites = {x.site for x in rows}
            site_counts[cohort] = {
                "observed": len(sites),
                "reported": reported,
                "difference": len(sites) - reported,
                "roles": dict(Counter(x.role for x in rows)),
                "eligible_test": sum(x.role == "test" and x.trainable for x in rows),
            }
        return {"populations": totals, "hospital_counts": site_counts}

    def audit(self) -> dict[str, object]:
        cohorts = Counter(r.cohort for r in self.rows)
        patients = {r.patient for r in self.rows}
        strata: dict[str, Counter[str]] = defaultdict(Counter)
        for r in self.rows:
            bucket = strata[".".join((r.cohort, r.site, r.role))]
            bucket["records"] += 1
            bucket["poor_image"] += int(not r.quality)
            if r.label >= 0:
                bucket[LABELS[r.label]] += 1
                bucket["incomplete"] += int(not r.complete)
                bucket["eligible_binary"] += int(r.trainable)
        return {
            "digest": self.fingerprint,
            "visual_input": "embedding" if self.embedding_width else "photograph",
            "embedding_width": self.embedding_width,
            "cohort_checks": self.cohort_checks(),
            "patients": len(patients),
            "counts": cohorts,
            "strata": dict(strata),
            "differences_from_report": {
                k: cohorts[k] - v
                for k, v in SIZES.items()
                if k != "pretraining" or self.embedding_width is None
            },
        }
