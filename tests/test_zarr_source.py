"""Tests for Module 3: Zarr DataSource for Daft."""

import os

import numpy as np
import pytest
import zarr

from hyperdata.mock_storage import generate_single_zarr
from hyperdata.zarr_source import (
    HyperZarrSource,
    _batch_slices,
    _ChunkSlice,
    _numpy_dtype_to_daft,
    _sample_id_from_path,
)


@pytest.fixture
def single_zarr(tmp_path):
    """Create a single Zarr store, return path to the .zarr directory."""
    sample_dir = str(tmp_path / "sample_0")
    generate_single_zarr(sample_dir, shape=(10, 32, 32), chunks=(5, 32, 32))
    return os.path.join(sample_dir, "sample.zarr")


@pytest.fixture
def multi_zarr(tmp_path):
    """Create multiple Zarr stores, return list of .zarr paths."""
    paths = []
    for i in range(3):
        sample_dir = str(tmp_path / f"sample_{i}")
        generate_single_zarr(sample_dir, shape=(10, 32, 32), chunks=(5, 32, 32))
        paths.append(os.path.join(sample_dir, "sample.zarr"))
    return paths


class TestSchemaInference:
    """Tests for schema inference from Zarr metadata."""

    def test_schema_columns(self, single_zarr):
        """Schema has 'id' (string) and 'tensor' columns."""
        source = HyperZarrSource([single_zarr])
        schema = source.schema
        names = schema.column_names()
        assert "id" in names
        assert "tensor" in names

    def test_id_column_type(self, single_zarr):
        """The 'id' column has string type."""
        from daft import DataType

        source = HyperZarrSource([single_zarr])
        schema = source.schema
        assert schema["id"].dtype == DataType.string()

    def test_tensor_column_type(self, single_zarr):
        """The 'tensor' column has tensor type with float32 values."""
        from daft import DataType

        source = HyperZarrSource([single_zarr])
        schema = source.schema
        expected = DataType.tensor(DataType.float32())
        assert schema["tensor"].dtype == expected

    def test_schema_mismatch_raises(self, tmp_path):
        """Mismatched dtype or trailing shape across stores raises ValueError."""
        # Store A: float32, (10, 32, 32)
        dir_a = str(tmp_path / "a")
        generate_single_zarr(dir_a, shape=(10, 32, 32), chunks=(5, 32, 32))
        path_a = os.path.join(dir_a, "sample.zarr")

        # Store B: float32 but different trailing shape (10, 16, 16)
        dir_b = str(tmp_path / "b")
        generate_single_zarr(dir_b, shape=(10, 16, 16), chunks=(5, 16, 16))
        path_b = os.path.join(dir_b, "sample.zarr")

        with pytest.raises(ValueError, match="Schema mismatch"):
            HyperZarrSource([path_a, path_b])


class TestRead:
    """Tests for HyperZarrSource.read() via Daft."""

    def test_single_store_row_count(self, single_zarr):
        """Reading a single Zarr store produces expected number of rows (one per chunk)."""
        source = HyperZarrSource([single_zarr])
        df = source.read()
        result = df.collect()
        # shape=(10, 32, 32) with chunks=(5, 32, 32) -> 2 chunks
        assert len(result) == 2

    def test_multi_store_row_count(self, multi_zarr):
        """Reading multiple Zarr stores produces rows from all stores."""
        source = HyperZarrSource(multi_zarr)
        df = source.read()
        result = df.collect()
        # Each store: 2 chunks, 3 stores -> 6 rows
        assert len(result) == 6

    def test_tensor_shape(self, single_zarr):
        """Tensor values have the correct trailing shape."""
        source = HyperZarrSource([single_zarr])
        df = source.read()
        result = df.collect()
        tensors = result.to_pydict()["tensor"]
        for t in tensors:
            arr = np.asarray(t)
            # Trailing dims are (32, 32); leading dim is chunk size (5)
            assert arr.shape[1:] == (32, 32)
            assert arr.shape[0] in (5, 10)  # chunk=5, last chunk could be smaller

    def test_id_values_populated(self, single_zarr):
        """ID column is populated with non-empty strings."""
        source = HyperZarrSource([single_zarr])
        df = source.read()
        result = df.collect()
        ids = result.to_pydict()["id"]
        assert all(isinstance(i, str) and len(i) > 0 for i in ids)

    def test_tensor_data_matches_zarr(self, single_zarr):
        """Data read via HyperZarrSource matches direct Zarr read."""
        arr_direct = np.asarray(zarr.open(single_zarr, mode="r")[:])

        source = HyperZarrSource([single_zarr])
        df = source.read()
        tensors = df.collect().to_pydict()["tensor"]
        arr_via_source = np.concatenate([np.asarray(t) for t in tensors], axis=0)

        np.testing.assert_array_equal(arr_direct, arr_via_source)


class TestPushdowns:
    """Tests for column pruning and limit pushdown."""

    def test_column_pushdown_id_only(self, single_zarr):
        """Selecting only the 'id' column works."""
        source = HyperZarrSource([single_zarr])
        df = source.read().select("id")
        result = df.collect()
        cols = result.column_names
        assert "id" in cols
        # 'tensor' may or may not be present depending on Daft's pushdown behavior
        ids = result.to_pydict()["id"]
        assert len(ids) == 2

    def test_limit_pushdown(self, multi_zarr):
        """Applying a limit reduces the number of rows returned."""
        source = HyperZarrSource(multi_zarr)
        df = source.read().limit(2)
        result = df.collect()
        assert len(result) <= 2

    def test_empty_paths_raises(self):
        """Constructing HyperZarrSource with empty paths raises ValueError."""
        with pytest.raises(ValueError, match="non-empty"):
            HyperZarrSource([])


class TestBatchSlices:
    """Unit tests for _batch_slices smart batching logic."""

    def test_single_slice_one_batch(self):
        """A single slice produces one batch."""
        slices = [_ChunkSlice("a.zarr", "s0", 0, 10)]
        batches = _batch_slices(slices, bytes_per_element=4, trailing_shape=(32, 32))
        assert len(batches) == 1
        assert batches[0] == slices

    def test_empty_slices(self):
        """Empty input produces no batches."""
        assert _batch_slices([], 4, (32, 32)) == []

    def test_splits_when_exceeding_target(self):
        """Slices exceeding target bytes are split into multiple batches."""
        # Each slice: 10 rows * 32*32 * 4 bytes = 40960 bytes
        slices = [_ChunkSlice("a.zarr", "s0", i * 10, (i + 1) * 10) for i in range(10)]
        # Target 100KB -> should split 10 slices (~400KB total) into multiple batches
        batches = _batch_slices(slices, bytes_per_element=4, trailing_shape=(32, 32), target_bytes=100_000)
        assert len(batches) > 1
        # All slices accounted for
        total = sum(len(b) for b in batches)
        assert total == 10

    def test_respects_target_size(self):
        """Each batch stays within target size (except the first slice)."""
        slices = [_ChunkSlice("a.zarr", "s0", i * 5, (i + 1) * 5) for i in range(20)]
        # Each slice: 5 * 16*16 * 4 = 5120 bytes
        target = 20_000  # ~3-4 slices per batch
        batches = _batch_slices(slices, bytes_per_element=4, trailing_shape=(16, 16), target_bytes=target)
        for batch in batches:
            batch_bytes = sum((s.stop - s.start) * 16 * 16 * 4 for s in batch)
            # First slice always goes in; subsequent slices may push over, but only by one slice
            assert batch_bytes <= target + 5120


class TestSampleIdFromPath:
    """Unit tests for _sample_id_from_path helper."""

    def test_typical_path(self):
        result = _sample_id_from_path("/data/raw/exp_2024_01/sample_0/sample.zarr")
        assert "exp_2024_01" in result
        assert "sample_0" in result

    def test_short_path(self):
        result = _sample_id_from_path("/data/test.zarr")
        assert len(result) > 0

    def test_trailing_slash(self):
        result = _sample_id_from_path("/data/raw/exp/sample/store.zarr/")
        assert len(result) > 0


class TestNumpyDtypeToDaft:
    """Unit tests for _numpy_dtype_to_daft helper."""

    def test_float32(self):
        from daft import DataType
        assert _numpy_dtype_to_daft(np.dtype("float32")) == DataType.float32()

    def test_int64(self):
        from daft import DataType
        assert _numpy_dtype_to_daft(np.dtype("int64")) == DataType.int64()

    def test_unsupported_dtype_raises(self):
        with pytest.raises(ValueError, match="Unsupported numpy dtype"):
            _numpy_dtype_to_daft(np.dtype("complex128"))
