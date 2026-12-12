import hashlib
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from protocol import digest

Vector = NDArray[np.float32]


class Embeddings:
    def __init__(self, source: Path) -> None:
        with np.load(source, allow_pickle=False) as archive:
            if sorted(archive.files) != ["embedding", "lesion"]:
                raise ValueError("expected lesion and embedding arrays")
            ids = archive["lesion"]
            values = archive["embedding"]
            if ids.ndim != 1 or ids.dtype.kind != "U" or not len(ids):
                raise ValueError("nonempty Unicode lesion index required")
            if values.ndim != 2 or values.shape[0] != len(ids) or values.shape[1] < 1:
                raise ValueError("feature matrix shape")
            if values.dtype.kind != "f" or not np.isfinite(values).all():
                raise ValueError("finite floating point features required")
            self.matrix = np.ascontiguousarray(values, dtype=np.float32)
        if not np.isfinite(self.matrix).all() or not np.all(
            np.any(self.matrix != 0, axis=1)
        ):
            raise ValueError("invalid float32 feature vector")
        self.width = int(self.matrix.shape[1])
        self.lookup = {str(key): i for i, key in enumerate(ids)}
        if len(self.lookup) != len(ids):
            raise ValueError("duplicate feature index")
        self.matrix.setflags(write=False)

    def get(self, key: str) -> Vector | None:
        index = self.lookup.get(key)
        if index is None:
            return None
        return np.asarray(self.matrix[index], dtype=np.float32)


def file_set(root: Path) -> tuple[dict[str, Path], str]:
    paths = {}
    signature = hashlib.sha256()
    for name in ("lesions.csv", "history.csv", "splits.csv", "embeddings.npz"):
        item = (root / name).resolve()
        if not item.is_relative_to(root.resolve()) or not item.is_file():
            raise ValueError("missing or external release component " + name)
        paths[name] = item
        signature.update(name.encode())
        signature.update(digest(item).encode())
    return paths, signature.hexdigest()
