"""Module 3: Zarr DataSource for Daft.

Implements HyperZarrSource — a custom Daft DataSource that reads Zarr arrays
and exposes them as Daft DataFrames with tensor columns.  Supports smart
batching of chunks, predicate pushdown (chunk pruning on a configurable
dimension), limit, and column pruning.
"""

from __future__ import annotations

import logging
import math
import os
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import zarr
from daft import DataType, Schema
from daft.expressions import Expression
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
    """Describes one chunk along a single dimension of a Zarr array."""

    zarr_path: str
    sample_id: str
    start: int
    stop: int


def _plan_chunk_slices(
    zarr_path: str, sample_id: str, dim: int = 0,
) -> list[_ChunkSlice]:
    """Return per-chunk slices along *dim* for *zarr_path*."""
    shape, _dtype, chunks = _read_zarr_metadata(zarr_path)
    dim_size = shape[dim]
    chunk_size = chunks[dim]
    slices: list[_ChunkSlice] = []
    for start in range(0, dim_size, chunk_size):
        stop = min(start + chunk_size, dim_size)
        slices.append(
            _ChunkSlice(zarr_path=zarr_path, sample_id=sample_id, start=start, stop=stop)
        )
    return slices


def _other_shape(shape: tuple[int, ...], dim: int) -> tuple[int, ...]:
    """Return all dimensions of *shape* except *dim*."""
    return shape[:dim] + shape[dim + 1 :]


def _batch_slices(
    all_slices: list[_ChunkSlice],
    bytes_per_element: int,
    other_shape: tuple[int, ...],
    target_bytes: int = TARGET_TASK_BYTES,
) -> list[list[_ChunkSlice]]:
    """Group adjacent chunk slices into batches targeting *target_bytes* each."""
    if not all_slices:
        return []

    other_elements = math.prod(other_shape) if other_shape else 1

    batches: list[list[_ChunkSlice]] = []
    current_batch: list[_ChunkSlice] = []
    current_bytes = 0

    for sl in all_slices:
        rows = sl.stop - sl.start
        chunk_bytes = rows * other_elements * bytes_per_element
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
# Predicate pushdown — chunk pruning
# ---------------------------------------------------------------------------


def _prune_slices_by_filter(
    slices: list[_ChunkSlice],
    filters: Expression,
    col_name: str,
) -> list[_ChunkSlice]:
    """Remove chunk slices that cannot satisfy *filters*.

    For each chunk ``[start, stop)``, evaluates the filter at both boundary
    values (``start`` and ``stop - 1``).  A chunk is **kept** if *either*
    boundary satisfies the filter — this is the conservative strategy that
    works correctly for ``>``, ``<``, ``>=``, ``<=``, ``between``, and ``==``.
    """
    if not slices:
        return slices

    starts = [sl.start for sl in slices]
    stops_m1 = [max(sl.start, sl.stop - 1) for sl in slices]

    mp_lo = MicroPartition.from_pydict({col_name: starts})
    mp_hi = MicroPartition.from_pydict({col_name: stops_m1})

    mask_lo = mp_lo.eval_expression_list([filters.alias("__keep__")]).to_pydict()["__keep__"]
    mask_hi = mp_hi.eval_expression_list([filters.alias("__keep__")]).to_pydict()["__keep__"]

    kept: list[_ChunkSlice] = []
    pruned = 0
    for i, sl in enumerate(slices):
        if mask_lo[i] or mask_hi[i]:
            kept.append(sl)
        else:
            pruned += 1

    if pruned > 0:
        logger.info(
            "Predicate pushdown on '%s': pruned %d/%d chunks",
            col_name, pruned, pruned + len(kept),
        )

    return kept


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
        dim: int = 0,
        dim_col: str | None = None,
    ) -> None:
        self._slices = slices
        self._schema = task_schema
        self._tensor_shape = tensor_shape
        self._columns = columns
        self._dim = dim
        self._dim_col = dim_col

    # -- DataSourceTask interface ------------------------------------------

    @property
    def schema(self) -> Schema:
        return self._schema

    def get_micro_partitions(self) -> Iterator[MicroPartition]:
        """Read all assigned slices and yield a single MicroPartition."""
        ids: list[str] = []
        tensors: list[np.ndarray] = []
        dim_values: list[int] = []

        # Group slices by zarr_path so we only open each store once.
        from itertools import groupby

        for zarr_path, group in groupby(self._slices, key=lambda s: s.zarr_path):
            arr = zarr.open(zarr_path, mode="r")
            ndim = len(arr.shape)
            for sl in group:
                slicing = [slice(None)] * ndim
                slicing[self._dim] = slice(sl.start, sl.stop)
                chunk_data: np.ndarray = np.asarray(arr[tuple(slicing)])
                ids.append(f"{sl.sample_id}:{sl.start}-{sl.stop}")
                tensors.append(chunk_data)
                dim_values.append(sl.start)

        if not ids:
            return

        # Build the result dict respecting column pushdown.
        need_id = self._columns is None or "id" in self._columns
        need_dim = (
            self._dim_col is not None
            and (self._columns is None or self._dim_col in self._columns)
        )
        need_tensor = self._columns is None or "tensor" in self._columns

        data: dict[str, list] = {}
        if need_id:
            data["id"] = ids
        if need_dim:
            data[self._dim_col] = dim_values
        if need_tensor:
            data["tensor"] = tensors

        logger.debug("ZarrReadTask: yielding %d rows from %d slices", len(ids), len(self._slices))
        yield MicroPartition.from_pydict(data)


# ---------------------------------------------------------------------------
# DataSource
# ---------------------------------------------------------------------------


class HyperZarrSource(DataSource):
    """Daft DataSource that reads a collection of Zarr stores as tensor rows.

    Each Zarr store is split along a configurable dimension into chunk-aligned
    slices.  Adjacent slices are batched together into scan tasks targeting
    ``target_task_bytes`` each.

    Parameters
    ----------
    zarr_paths : list[str]
        Filesystem paths to Zarr stores (typically from a LanceDB query).
    target_task_bytes : int
        Approximate byte budget per scan task (default 256 MB).
    dim_columns : dict[int, str] | None
        Mapping from dimension index to output column name.  The declared
        dimension is used for chunk-level predicate pushdown (pruning) and
        exposed as an ``int64`` column in the output schema.

        Default: ``{0: "time"}`` — dimension 0 is treated as the time axis.

        .. note::
            The MVP supports exactly **one** prunable dimension.
            Multi-dimension pruning is a planned future enhancement.
    """

    def __init__(
        self,
        zarr_paths: list[str],
        target_task_bytes: int = TARGET_TASK_BYTES,
        dim_columns: dict[int, str] | None = None,
    ) -> None:
        if not zarr_paths:
            raise ValueError("zarr_paths must be a non-empty list")

        if dim_columns is None:
            dim_columns = {0: "time"}
        if len(dim_columns) != 1:
            raise ValueError(
                "dim_columns must contain exactly one entry "
                "(multi-dimension pruning is not yet supported)"
            )

        self._zarr_paths = zarr_paths
        self._target_task_bytes = target_task_bytes

        # Unpack the single prunable dimension.
        self._prune_dim, self._prune_col = next(iter(dim_columns.items()))

        # Infer schema from the first store.
        shape, dtype, chunks = _read_zarr_metadata(zarr_paths[0])
        self._shape = shape
        self._dtype = dtype
        self._chunks = chunks

        if self._prune_dim < 0 or self._prune_dim >= len(shape):
            raise ValueError(
                f"dim_columns key {self._prune_dim} is out of range "
                f"for Zarr shape {shape}"
            )

        self._other_shape = _other_shape(shape, self._prune_dim)

        # Validate that all stores share the same dtype and compatible shape.
        for zp in zarr_paths[1:]:
            s, d, _c = _read_zarr_metadata(zp)
            other = _other_shape(s, self._prune_dim)
            if d != dtype or other != self._other_shape:
                raise ValueError(
                    f"Schema mismatch: {zp} has dtype={d}, other_shape={other}; "
                    f"expected dtype={dtype}, other_shape={self._other_shape}"
                )

        daft_value_type = _numpy_dtype_to_daft(dtype)
        self._tensor_dtype = DataType.tensor(daft_value_type)
        self._daft_schema = Schema.from_pydict(
            {
                "id": DataType.string(),
                self._prune_col: DataType.int64(),
                "tensor": self._tensor_dtype,
            }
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
            all_slices.extend(_plan_chunk_slices(zp, sample_id, dim=self._prune_dim))

        # 2. Predicate pushdown — chunk-level pruning.
        if pushdowns.filters is not None:
            required_cols = pushdowns.filter_required_column_names()
            if required_cols and required_cols <= {self._prune_col}:
                all_slices = _prune_slices_by_filter(
                    all_slices, pushdowns.filters, self._prune_col,
                )

        # 3. Apply limit pushdown (at the chunk level).
        if pushdowns.limit is not None:
            all_slices = all_slices[: pushdowns.limit]

        if not all_slices:
            return

        # 4. Smart batching.
        bytes_per_element = self._dtype.itemsize
        batches = _batch_slices(
            all_slices,
            bytes_per_element,
            self._other_shape,
            target_bytes=self._target_task_bytes,
        )

        logger.info(
            "HyperZarrSource: planned %d tasks from %d slices across %d stores",
            len(batches),
            len(all_slices),
            len(self._zarr_paths),
        )

        # 5. Yield one ZarrReadTask per batch.
        for batch in batches:
            yield ZarrReadTask(
                slices=batch,
                task_schema=self._daft_schema,
                tensor_shape=self._other_shape,
                columns=pushdowns.columns,
                dim=self._prune_dim,
                dim_col=self._prune_col,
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
