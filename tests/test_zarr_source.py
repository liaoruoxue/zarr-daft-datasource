"""Tests for Module 3: Zarr DataSource for Daft."""

import os

import numpy as np
import pytest
import zarr

from hyperdata.mock_storage import generate_single_zarr
from hyperdata.zarr_source import HyperZarrSource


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
