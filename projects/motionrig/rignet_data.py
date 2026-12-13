"""Read the pinned UniRig archive and its official RigNet split without executing object pickles."""

from __future__ import annotations

import hashlib
import io
import pickletools
import re
import zipfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np

ARCHIVE = "2b1742d34f24eccde1fb78f1992304b26a27562daff3b5d9c9f457225221b45f"
SPLIT = "6d62c7d4f8f189b31d3c148f678dac52dd46e3c469a24abaa8e24eec55e38e27"


def checked(path: Path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError("Unexpected RigNet file digest")
    return path


def read_parents(data):
    """Only read literal integer and None opcodes in the pinned object array."""
    with zipfile.ZipFile(io.BytesIO(data)) as file:
        stream = io.BytesIO(file.read("parents.npy"))
    if np.lib.format.read_magic(stream) != (1, 0):
        raise ValueError("Unexpected parent format")
    shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
    if dtype.kind != "O":
        with np.load(io.BytesIO(data)) as d:
            return d["parents"].astype(np.int64)
    parents = []
    active = False
    for op, value, _ in pickletools.genops(stream.read()):
        if op.name == "EMPTY_LIST":
            active = True
        elif active and op.name in ("BININT", "BININT1", "BININT2", "NONE"):
            parents.append(-1 if value is None else value)
        elif active and op.name in ("APPEND", "APPENDS"):
            break
    if (len(parents),) != shape:
        raise ValueError("Unexpected parent list")
    return np.array(parents, dtype=np.int64)


def load(data):
    with np.load(io.BytesIO(data), allow_pickle=False) as d:
        return {
            "vertices": d["vertices"].astype("f"), "joints": d["joints"].astype("f"), "parents": read_parents(data),
            "skin": d["skin"].astype("f"), "faces": d["faces"].astype(np.int64),
        }


@contextmanager
def indexed(folder):
    test = checked(folder / "test.txt", SPLIT).read_text().replace("rignet/", "").splitlines()
    with zipfile.ZipFile(checked(folder / "data.zip", ARCHIVE)) as archive:
        files = {}
        for file in archive.namelist():
            match = re.search(r"(?:^|/)([0-9]+)/raw_data.npz$", file)
            if match:
                name = match[1]
                if name in files:
                    raise ValueError("Duplicate RigNet identity")
                files[name] = file
        if len(test) != 270 or len(set(test)) != 270 or set(test) - set(files):
            raise ValueError("Unmatched test split")
        yield archive, files, test


def examples(folder, group):
    with indexed(folder) as (archive, files, test):
        ids = test if group == "test" else sorted(set(files) - set(test), key=int)[:8]
        for name in ids:
            data = archive.read(files[name])
            yield name, hashlib.sha256(data).hexdigest(), load(data)
