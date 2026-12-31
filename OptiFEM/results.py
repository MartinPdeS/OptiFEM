"""Chunked simulation snapshots, append-only frame sequences and bounded spatial queries."""

from pathlib import Path
import json
import os
from uuid import uuid4

import numpy as np


_SCHEMA = "optifem-results/1"


class ResultStore:
    """Immutable HDF5 results. Use as a context manager on trusted local files.

    Write to a private sibling and publish only a complete file. Readers hold
    dataset handles, not materialized arrays. All coordinates use metres.
    """

    def __init__(self, path, *, create=False, metadata=None):
        import h5py

        self.path = Path(path)
        self.temporary = self.path.with_name(f".{self.path.name}.{uuid4().hex}.tmp") if create else None
        if create and self.path.exists():
            raise FileExistsError(self.path)
        self.file = h5py.File(self.temporary or self.path, "x" if create else "r")
        try:
            if create:
                self.file.attrs["schema"] = _SCHEMA
                self.file.create_group("fields")
                self.file.create_group("frames")
                self.set_metadata(metadata or {})
            elif self.file.attrs.get("schema") != _SCHEMA or not self.file.attrs.get("complete") or not {"metadata", "fields", "frames"}.issubset(self.file) or ("points" in self.file) != ("cells" in self.file):
                raise ValueError("Incomplete or unsupported result file")
        except BaseException:
            self.file.close()
            if self.temporary:
                self.temporary.unlink(missing_ok=True)
            raise

    def __enter__(self):
        return self

    def __exit__(self, kind, value, traceback):
        try:
            try:
                if self.temporary and kind is None:
                    self.file.attrs["complete"] = True
                    self.file.flush()
            finally:
                self.file.close()
            if self.temporary and kind is None:
                os.link(self.temporary, self.path)
        finally:
            if self.temporary:
                self.temporary.unlink(missing_ok=True)

    def set_metadata(self, record):
        """Store small JSON metadata separately from mesh and sampled quantities."""
        raw = json.dumps(record, allow_nan=False, ensure_ascii=False).encode()
        if "metadata" in self.file:
            del self.file["metadata"]
        self.file.create_dataset("metadata", data=np.frombuffer(raw, dtype=np.uint8), chunks=True, fletcher32=True)

    @property
    def metadata(self):
        return json.loads(self.file["metadata"][:].tobytes())

    @staticmethod
    def _name(name):
        if not isinstance(name, str) or not name or name in (".", "..") or "/" in name or "\0" in name:
            raise ValueError("Expected a single nonempty dataset name")
        return name

    def put(self, name, values, *, unit, location="sample"):
        """Write a numeric dataset in bounded chunks, preserving complex values."""
        if not isinstance(unit, str):
            raise ValueError("Expected a field unit string")
        if location not in ("node", "cell", "sample"):
            raise ValueError("Invalid field location")
        a = np.asarray(values)
        if not a.size or not a.ndim or a.dtype.kind not in "iufc":
            raise ValueError("Expected a nonempty numeric array")
        if location != "sample" and len(a) != len(self.file["points" if location == "node" else "cells"]):
            raise ValueError("Field and mesh lengths differ")
        group = self.file["fields"]
        target = group.create_dataset(self._name(name), shape=a.shape, dtype=a.dtype, chunks=True, compression="lzf", shuffle=True, fletcher32=True)
        try:
            for region in target.iter_chunks():
                block = a[region]
                if not np.isfinite(block).all():
                    raise ValueError("Nonfinite field")
                target[region] = block
            target.attrs.update(unit=unit, location=location)
        except BaseException:
            del group[name]
            raise

    def mesh(self, points, cells):
        """Store mesh connectivity and coordinates in metres."""
        points, cells = np.asarray(points), np.asarray(cells)
        if points.ndim != 2 or points.shape[1] not in (2, 3) or points.dtype.kind not in "iuf" or cells.ndim != 2 or cells.dtype.kind not in "iu" or not cells.size or cells.min() < 0 or cells.max() >= len(points):
            raise ValueError("Invalid mesh arrays")
        for key, data in (("points", points), ("cells", cells)):
            self.put(key, data, unit="m" if key == "points" else "1")
            self.file.move("fields/" + key, key)

    def append(self, name, time, values, *, unit):
        """Append one fixed-shape frame at a strictly increasing time in seconds."""
        a = np.asarray(values)
        if not isinstance(unit, str) or not a.ndim or not a.size or a.dtype.kind not in "iufc" or not np.isfinite(time) or not np.isfinite(a).all():
            raise ValueError("Invalid frame")
        group = self.file["frames"].require_group(self._name(name))
        if "time" not in group:
            group.create_dataset("time", shape=(0,), maxshape=(None,), dtype="f8", fletcher32=True)
            group.create_dataset("values", shape=(0, *a.shape), maxshape=(None, *a.shape), dtype=a.dtype, compression="lzf", fletcher32=True)
            group.attrs["unit"] = unit
        t, v = group["time"], group["values"]
        if (len(t) and t[-1] >= time) or a.shape != v.shape[1:] or a.dtype != v.dtype or unit != group.attrs["unit"]:
            raise ValueError("Incompatible frame or time")
        i = len(t)
        v.resize(i + 1, axis=0)
        v[i] = a
        t.resize(i + 1, axis=0)
        t[i] = time

    def __getitem__(self, name):
        """Return a lazy field. Slice before converting to NumPy."""
        return self.file["fields"][self._name(name)]

    def region(self, name, *, low, high, stride=1, block=65536):
        """Yield indices, coordinates and nodal samples inside a closed box."""
        points, field = self.file["points"], self[name]
        low, high = np.asarray(low), np.asarray(high)
        if field.attrs["location"] != "node" or low.shape != high.shape or low.shape != (points.shape[1],) or not np.all(np.isfinite([low, high])) or np.any(low > high) or type(stride) != int or type(block) != int or min(stride, block) < 1:
            raise ValueError("Expected a nodal field, finite ordered box and positive block and stride")
        for start in range(0, len(points), block):
            x = points[start : start + block]
            idx = np.flatnonzero(((x >= low) & (x <= high)).all(axis=1))
            idx = idx[(start + idx) % stride == 0]
            if len(idx):
                yield start + idx, x[idx], field[start : start + block][idx]

    def validate(self):
        """Read all checksummed chunks and check frame alignment after transfer."""
        for name, data in self.file["fields"].items():
            location = data.attrs.get("location")
            if not isinstance(data.attrs.get("unit"), str) or location not in ("node", "cell", "sample"):
                raise ValueError(f"Invalid field metadata for {name}")
            if location != "sample":
                mesh = self.file.get("points" if location == "node" else "cells")
                if mesh is None or len(data) != len(mesh):
                    raise ValueError(f"Field and mesh lengths differ for {name}")
        for data in [self.file["metadata"], *self.file["fields"].values(), *(self.file[k] for k in ("points", "cells") if k in self.file)]:
            for key in data.iter_chunks():
                if not np.isfinite(data[key]).all():
                    raise ValueError("Nonfinite result chunk")
        for group in self.file["frames"].values():
            if not isinstance(group.attrs.get("unit"), str):
                raise ValueError("Missing frame unit")
            times = group["time"][:]
            values = group["values"]
            if len(times) != len(values) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
                raise ValueError("Inconsistent frame series")
            for key in values.iter_chunks():
                if not np.isfinite(values[key]).all():
                    raise ValueError("Nonfinite result frame")
        return self.metadata

    def mapped(self, name, path):
        """Publish a NumPy field copy chunk by chunk, returning a read-only memory map."""
        path = Path(path)
        source = self[name]
        temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
        try:
            dest = np.lib.format.open_memmap(temporary, mode="w+", dtype=source.dtype, shape=source.shape)
            for region in source.iter_chunks():
                dest[region] = source[region]
            dest.flush()
            del dest
            os.link(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
        return np.load(path, mmap_mode="r", allow_pickle=False)

    def probe(self, name, points, *, block=8192):
        """Interpolate scalar probes in metres without loading the complete mesh.

        Uses linear barycentric weights at nodes or constant cell values.
        The first containing cell wins for discontinuous fields on shared faces.
        """
        nodes, cells = self.file["points"], self.file["cells"]
        values = self[name]
        dim = nodes.shape[1]
        queries = np.asarray(points, dtype=float)
        if queries.ndim != 2 or queries.shape[1] != dim or not len(queries) or not np.isfinite(queries).all() or type(block) != int or block <= 0:
            raise ValueError("Invalid probe coordinates or block size")
        if cells.shape[1] != dim + 1 or values.ndim != 1 or values.attrs["location"] not in ("node", "cell"):
            raise ValueError("Probes require a linear simplex mesh and scalar field")
        result = np.empty(len(queries), dtype=np.result_type(values.dtype, float))
        missing = np.ones(len(queries), bool)
        for start in range(0, len(cells), block):
            ids = cells[start : start + block]
            unique, reverse = np.unique(ids.ravel(), return_inverse=True)
            xyz = nodes[unique][reverse.reshape(ids.shape)]
            lo, hi = xyz.min(axis=1), xyz.max(axis=1)
            for i in np.flatnonzero(missing):
                point = queries[i]
                tolerance = (hi - lo) * 1e-10
                candidates = np.flatnonzero(((lo - tolerance <= point) & (point <= hi + tolerance)).all(axis=1))
                if not candidates.size:
                    continue
                vertices = xyz[candidates]
                bary = np.linalg.solve((vertices[:, 1:] - vertices[:, :1]).transpose(0, 2, 1), (point - vertices[:, 0])[:, :, None])[:, :, 0]
                inside = np.flatnonzero((bary.min(axis=1) >= -1e-10) & (bary.sum(axis=1) <= 1 + 1e-10))
                if inside.size:
                    cell = candidates[inside[0]]
                    if values.attrs["location"] == "cell":
                        result[i] = values[start + cell]
                    else:
                        weights = bary[inside[0]]
                        result[i] = np.r_[1 - weights.sum(), weights] @ np.array([values[j] for j in ids[cell]])
                    missing[i] = False
            if not missing.any():
                return result
        raise ValueError("Probe outside stored domain")
