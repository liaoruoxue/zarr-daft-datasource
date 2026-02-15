"""Module 3: Zarr DataSource for Daft.

Implements HyperZarrSource — a custom Daft DataSource that reads Zarr arrays
and exposes them as Daft DataFrames with tensor columns.  Supports smart
batching of chunks and basic predicate pushdown (limit, column pruning).
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import zarr
from daft import DataType, Schema
from daft.io.pushdowns import Pushdowns
from daft.io.source import DataSource, DataSourceTask
from daft.recordbatch import MicroPartition

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

#: Target bytes per scan task for smart batching (default 256 MB).
TARGET_TASK_BYTES: int = 256 * 1024 * 1024


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _read_zarr_metadata(zarr_path: str) -> tuple[tuple[int, ...], np.dtype, tuple[int, ...]]:
    """Return (shape, dtype, chunks) for a Zarr store without loading data."""
    arr = zarr.open(zarr_path, mode="r")
    return tuple(arr.shape), arr.dtype, tuple(arr.chunks)


def _numpy_dtype_to_daft(dtype: np.dtype) -> DataType:
    """Map a NumPy dtype to the corresponding Daft DataType."""
    mapping = {
        np.dtype("float16"): DataType.float32,
        np.dtype("float32"): DataType.float32,
        np.dtype("float64"): DataType.float64,
        np.dtype("int8"): DataType.int8,
        np.dtype("int16"): DataType.int16,
        np.dtype("int32"): DataType.int32,
        np.dtype("int64"): DataType.int64,
        np.dtype("uint8"): DataType.uint8,
        np.dtype("uint16"): DataType.uint16,
        np.dtype("uint32"): DataType.uint32,
        np.dtype("uint64"): DataType.uint64,
    }
    factory = mapping.get(dtype)
    if factory is None:
        raise ValueError(f"Unsupported numpy dtype: {dtype}")
    return factory()


# ---------------------------------------------------------------------------
# Chunk planning helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _ChunkSlice:
    """Describes one chunk along the leading (0-th) dimension of a Zarr array."""

    zarr_path: str
    sample_id: str
    start: int
    stop: int


def _plan_chunk_slices(zarr_path: str, sample_id: str) -> list[_ChunkSlice]:
    """Return per-chunk slices along dimension 0 for *zarr_path*."""
    shape, _dtype, chunks = _read_zarr_metadata(zarr_path)
    dim0 = shape[0]
    chunk0 = chunks[0]
    slices: list[_ChunkSlice] = []
    for start in range(0, dim0, chunk0):
        stop = min(start + chunk0, dim0)
        slices.append(_ChunkSlice(zarr_path=zarr_path, sample_id=sample_id, start=start, stop=stop))
    return slices


def _batch_slices(
    all_slices: list[_ChunkSlice],
    bytes_per_element: int,
    trailing_shape: tuple[int, ...],
    target_bytes: int = TARGET_TASK_BYTES,
) -> list[list[_ChunkSlice]]:
    """Group adjacent chunk slices into batches targeting *target_bytes* each."""
    if not all_slices:
        return []

    trailing_elements = 1
    for s in trailing_shape:
        trailing_elements *= s

    batches: list[list[_ChunkSlice]] = []
    current_batch: list[_ChunkSlice] = []
    current_bytes = 0

    for sl in all_slices:
        rows = sl.stop - sl.start
        chunk_bytes = rows * trailing_elements * bytes_per_element
        if current_batch and current_bytes + chunk_bytes > target_bytes:
            batches.append(current_batch)
            current_batch = []
            current_bytes = 0
        current_batch.append(sl)
        current_bytes += chunk_bytes

    if current_batch:
        batches.append(current_batch)

    return batches


# ---------------------------------------------------------------------------
# DataSourceTask
# ---------------------------------------------------------------------------


class ZarrReadTask(DataSourceTask):
    """Reads a batch of Zarr chunk slices and yields MicroPartitions."""

    def __init__(
        self,
        slices: list[_ChunkSlice],
        task_schema: Schema,
        tensor_shape: tuple[int, ...],
        columns: list[str] | None = None,
    ) -> None:
        self._slices = slices
        self._schema = task_schema
        self._tensor_shape = tensor_shape
        self._columns = columns

    # -- DataSourceTask interface ------------------------------------------

    @property
    def schema(self) -> Schema:
        return self._schema

    def get_micro_partitions(self) -> Iterator[MicroPartition]:
        """Read all assigned slices and yield a single MicroPartition."""
        ids: list[str] = []
        tensors: list[np.ndarray] = []

        # Group slices by zarr_path so we only open each store once.
        from itertools import groupby

        for zarr_path, group in groupby(self._slices, key=lambda s: s.zarr_path):
            arr = zarr.open(zarr_path, mode="r")
            for sl in group:
                chunk_data: np.ndarray = np.asarray(arr[sl.start : sl.stop])
                ids.append(f"{sl.sample_id}:{sl.start}-{sl.stop}")
                tensors.append(chunk_data)

        if not ids:
            return

        # Build the result dict respecting column pushdown.
        need_id = self._columns is None or "id" in self._columns
        need_tensor = self._columns is None or "tensor" in self._columns

        data: dict[str, list] = {}
        if need_id:
            data["id"] = ids
        if need_tensor:
            data["tensor"] = tensors

        logger.debug("ZarrReadTask: yielding %d rows from %d slices", len(ids), len(self._slices))
        yield MicroPartition.from_pydict(data)


# ---------------------------------------------------------------------------
# DataSource
# ---------------------------------------------------------------------------


class HyperZarrSource(DataSource):
    """Daft DataSource that reads a collection of Zarr stores as tensor rows.

    Each Zarr store is split along dimension 0 into chunk-aligned slices.
    Adjacent slices are batched together into scan tasks targeting
    ``target_task_bytes`` each.

    Parameters
    ----------
    zarr_paths : list[str]
        Filesystem paths to Zarr stores (typically from a LanceDB query).
    target_task_bytes : int
        Approximate byte budget per scan task (default 256 MB).
    """

    def __init__(
        self,
        zarr_paths: list[str],
        target_task_bytes: int = TARGET_TASK_BYTES,
    ) -> None:
        if not zarr_paths:
            raise ValueError("zarr_paths must be a non-empty list")

        self._zarr_paths = zarr_paths
        self._target_task_bytes = target_task_bytes

        # Infer schema from the first store.
        shape, dtype, chunks = _read_zarr_metadata(zarr_paths[0])
        self._shape = shape
        self._dtype = dtype
        self._chunks = chunks
        # Trailing shape is everything after dimension 0.
        self._trailing_shape = shape[1:] if len(shape) > 1 else (1,)
        self._chunk_shape_0 = chunks[0]

        # Validate that all stores share the same dtype and trailing shape.
        for zp in zarr_paths[1:]:
            s, d, _c = _read_zarr_metadata(zp)
            trailing = s[1:] if len(s) > 1 else (1,)
            if d != dtype or trailing != self._trailing_shape:
                raise ValueError(
                    f"Schema mismatch: {zp} has dtype={d}, trailing_shape={trailing}; "
                    f"expected dtype={dtype}, trailing_shape={self._trailing_shape}"
                )

        daft_value_type = _numpy_dtype_to_daft(dtype)
        self._tensor_dtype = DataType.tensor(daft_value_type)
        self._daft_schema = Schema.from_pydict(
            {"id": DataType.string(), "tensor": self._tensor_dtype}
        )

    # -- DataSource interface -----------------------------------------------

    @property
    def name(self) -> str:
        return "HyperZarrSource"

    @property
    def schema(self) -> Schema:
        return self._daft_schema

    def get_tasks(self, pushdowns: Pushdowns) -> Iterator[DataSourceTask]:
        """Plan scan tasks with smart batching and pushdown support."""
        # 1. Collect all chunk slices across all Zarr stores.
        all_slices: list[_ChunkSlice] = []
        for zp in self._zarr_paths:
            sample_id = _sample_id_from_path(zp)
            all_slices.extend(_plan_chunk_slices(zp, sample_id))

        # 2. Apply limit pushdown (at the chunk level).
        if pushdowns.limit is not None:
            all_slices = all_slices[: pushdowns.limit]

        if not all_slices:
            return

        # 3. Smart batching.
        bytes_per_element = self._dtype.itemsize
        batches = _batch_slices(
            all_slices,
            bytes_per_element,
            self._trailing_shape,
            target_bytes=self._target_task_bytes,
        )

        logger.info(
            "HyperZarrSource: planned %d tasks from %d slices across %d stores",
            len(batches),
            len(all_slices),
            len(self._zarr_paths),
        )

        # 4. Yield one ZarrReadTask per batch.
        for batch in batches:
            yield ZarrReadTask(
                slices=batch,
                task_schema=self._daft_schema,
                tensor_shape=self._trailing_shape,
                columns=pushdowns.columns,
            )


def _sample_id_from_path(zarr_path: str) -> str:
    """Derive a human-readable sample id from a Zarr store path."""
    # e.g. /data/raw/exp_2024_01/sample_0/sample.zarr -> exp_2024_01/sample_0
    parts = zarr_path.rstrip("/").split(os.sep)
    # Walk backwards to find meaningful components
    meaningful: list[str] = []
    for p in reversed(parts):
        if p.endswith(".zarr"):
            continue
        meaningful.append(p)
        if meaningful.__len__() >= 2:
            break
    meaningful.reverse()
    return "/".join(meaningful) if meaningful else os.path.basename(zarr_path)
