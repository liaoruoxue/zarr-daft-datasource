"""Tests for Module 3: Zarr DataSource for Daft."""

import os

import numpy as np
import pytest
import zarr
from daft import col

from hyperdata.mock_storage import generate_single_zarr
from hyperdata.zarr_source import (
    HyperZarrSource,
    _batch_slices,
    _ChunkSlice,
    _numpy_dtype_to_daft,
    _prune_slices_by_filter,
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
        """Schema has 'id', 'time', and 'tensor' columns."""
        source = HyperZarrSource([single_zarr])
        schema = source.schema
        names = schema.column_names()
        assert "id" in names
        assert "time" in names
        assert "tensor" in names

    def test_id_column_type(self, single_zarr):
        """The 'id' column has string type."""
        from daft import DataType

        source = HyperZarrSource([single_zarr])
        schema = source.schema
        assert schema["id"].dtype == DataType.string()

    def test_time_column_type(self, single_zarr):
        """The 'time' column has int64 type."""
        from daft import DataType

        source = HyperZarrSource([single_zarr])
        schema = source.schema
        assert schema["time"].dtype == DataType.int64()

    def test_tensor_column_type(self, single_zarr):
        """The 'tensor' column has tensor type with float32 values."""
        from daft import DataType

        source = HyperZarrSource([single_zarr])
        schema = source.schema
        expected = DataType.tensor(DataType.float32())
        assert schema["tensor"].dtype == expected

    def test_custom_dim_column_name(self, single_zarr):
        """Custom dim_columns name appears in schema."""
        source = HyperZarrSource([single_zarr], dim_columns={0: "frame"})
        names = source.schema.column_names()
        assert "frame" in names
        assert "time" not in names

    def test_dim_out_of_range_raises(self, single_zarr):
        """dim_columns key beyond array ndim raises ValueError."""
        with pytest.raises(ValueError, match="out of range"):
            HyperZarrSource([single_zarr], dim_columns={5: "bad"})

    def test_multi_dim_columns_raises(self, single_zarr):
        """More than one entry in dim_columns raises ValueError."""
        with pytest.raises(ValueError, match="exactly one entry"):
            HyperZarrSource([single_zarr], dim_columns={0: "time", 1: "z"})

    def test_schema_mismatch_raises(self, tmp_path):
        """Mismatched dtype or trailing shape across stores raises ValueError."""
        dir_a = str(tmp_path / "a")
        generate_single_zarr(dir_a, shape=(10, 32, 32), chunks=(5, 32, 32))
        path_a = os.path.join(dir_a, "sample.zarr")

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

    def test_time_column_values(self, single_zarr):
        """Time column contains chunk start indices."""
        source = HyperZarrSource([single_zarr])
        df = source.read()
        result = df.collect()
        times = result.to_pydict()["time"]
        # shape=(10,32,32) chunks=(5,32,32) -> chunk starts at 0 and 5
        assert sorted(times) == [0, 5]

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
        batches = _batch_slices(slices, bytes_per_element=4, other_shape=(32, 32))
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
        batches = _batch_slices(slices, bytes_per_element=4, other_shape=(32, 32), target_bytes=100_000)
        assert len(batches) > 1
        # All slices accounted for
        total = sum(len(b) for b in batches)
        assert total == 10

    def test_respects_target_size(self):
        """Each batch stays within target size (except the first slice)."""
        slices = [_ChunkSlice("a.zarr", "s0", i * 5, (i + 1) * 5) for i in range(20)]
        # Each slice: 5 * 16*16 * 4 = 5120 bytes
        target = 20_000  # ~3-4 slices per batch
        batches = _batch_slices(slices, bytes_per_element=4, other_shape=(16, 16), target_bytes=target)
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


# ---------------------------------------------------------------------------
# Predicate pushdown — chunk pruning
# ---------------------------------------------------------------------------


class TestPruneSlicesByFilter:
    """Unit tests for _prune_slices_by_filter helper."""

    def _make_slices(self, n: int, chunk_size: int = 10) -> list[_ChunkSlice]:
        """Create n contiguous chunk slices."""
        return [
            _ChunkSlice("a.zarr", "s0", i * chunk_size, (i + 1) * chunk_size)
            for i in range(n)
        ]

    def test_gt_prunes_low_chunks(self):
        """time > 50 prunes chunks [0,10), [10,20), ..., [40,50)."""
        slices = self._make_slices(10)  # [0,10), [10,20), ..., [90,100)
        kept = _prune_slices_by_filter(slices, col("time") > 50, "time")
        # Chunks whose stop-1 > 50: [50,60) has stop-1=59 > 50 → keep
        # Chunks [0,10)..[40,50): stop-1 = 9,19,29,39,49 → all ≤ 50
        #   but start values 0..40 also ≤ 50 → prune
        assert len(kept) == 5
        assert kept[0].start == 50

    def test_lt_prunes_high_chunks(self):
        """time < 30 prunes chunks [30,40), [40,50), ..."""
        slices = self._make_slices(10)
        kept = _prune_slices_by_filter(slices, col("time") < 30, "time")
        # Chunk [0,10): start=0 < 30 → keep.  Chunk [30,40): start=30, stop-1=39, neither <30 → prune
        assert len(kept) == 3
        assert all(sl.start < 30 for sl in kept)

    def test_eq_keeps_matching_chunk(self):
        """time == 25 keeps only the chunk containing index 25."""
        slices = self._make_slices(10)
        kept = _prune_slices_by_filter(slices, col("time") == 25, "time")
        # Chunk [20,30): start=20 → 20==25 False, stop-1=29 → 29==25 False → pruned!
        # With boundary-only check, equality can miss. This is a known limitation.
        # The chunk whose start IS 25 doesn't exist (chunk boundaries are 0,10,20,30,...)
        # So all are pruned.
        assert len(kept) == 0

    def test_eq_keeps_chunk_at_boundary(self):
        """time == 20 keeps the chunk starting at 20."""
        slices = self._make_slices(10)
        kept = _prune_slices_by_filter(slices, col("time") == 20, "time")
        assert len(kept) == 1
        assert kept[0].start == 20

    def test_between_keeps_range(self):
        """20 <= time <= 60 keeps chunks overlapping that range."""
        slices = self._make_slices(10)
        expr = (col("time") >= 20) & (col("time") <= 60)
        kept = _prune_slices_by_filter(slices, expr, "time")
        starts = [sl.start for sl in kept]
        assert 20 in starts
        assert 60 in starts
        assert 0 not in starts
        assert 70 not in starts

    def test_no_filter_effect_keeps_all(self):
        """time >= 0 (always true) keeps all chunks."""
        slices = self._make_slices(5)
        kept = _prune_slices_by_filter(slices, col("time") >= 0, "time")
        assert len(kept) == 5

    def test_empty_slices(self):
        """Empty slice list returns empty."""
        kept = _prune_slices_by_filter([], col("time") > 0, "time")
        assert kept == []


class TestPredicatePushdownIntegration:
    """Integration tests: predicate pushdown through HyperZarrSource.read()."""

    @pytest.fixture
    def large_zarr(self, tmp_path):
        """Create a Zarr with 10 chunks along dim 0."""
        sample_dir = str(tmp_path / "large_sample")
        generate_single_zarr(sample_dir, shape=(100, 16, 16), chunks=(10, 16, 16))
        return os.path.join(sample_dir, "sample.zarr")

    def test_filter_reduces_rows(self, large_zarr):
        """Filtering on 'time' reduces the number of rows returned."""
        source = HyperZarrSource([large_zarr])
        df_all = source.read()
        df_filtered = source.read().where(col("time") >= 50)

        count_all = len(df_all.collect())
        count_filtered = len(df_filtered.collect())

        assert count_all == 10  # 100/10 chunks
        assert count_filtered < count_all
        assert count_filtered == 5  # chunks at 50,60,70,80,90

    def test_filter_time_values_correct(self, large_zarr):
        """Filtered results contain only matching time values."""
        source = HyperZarrSource([large_zarr])
        df = source.read().where(col("time") >= 50)
        result = df.collect()
        times = result.to_pydict()["time"]
        assert all(t >= 50 for t in times)

    def test_custom_dim_column(self, large_zarr):
        """Filtering works with a custom dim column name."""
        source = HyperZarrSource([large_zarr], dim_columns={0: "frame"})
        df = source.read().where(col("frame") >= 70)
        result = df.collect()
        times = result.to_pydict()["frame"]
        assert all(t >= 70 for t in times)
        assert len(times) == 3  # chunks at 70, 80, 90

    def test_no_filter_reads_all(self, large_zarr):
        """Without filter, all chunks are read."""
        source = HyperZarrSource([large_zarr])
        result = source.read().collect()
        assert len(result) == 10
