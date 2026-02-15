"""Tests for Module 4: HyperData Client."""

import os

import daft
import numpy as np
import pytest
import torch

from hyperdata.client import HyperDataset
from hyperdata.mock_storage import generate_zarr_dataset


@pytest.fixture
def dataset_env(tmp_path):
    """Set up a small dataset + LanceDB for client tests."""
    data_dir = str(tmp_path / "raw")
    db_path = str(tmp_path / "client.lancedb")
    generate_zarr_dataset(
        data_dir, num_experiments=2, samples_per_exp=2, shape=(10, 32, 32), chunks=(5, 32, 32)
    )
    return data_dir, db_path


@pytest.fixture
def connected_ds(dataset_env):
    """Return a HyperDataset that has been connected and ingested."""
    data_dir, db_path = dataset_env
    ds = HyperDataset.connect(db_path)
    ds.ingest(data_dir)
    return ds


class TestHyperDatasetConnect:
    """Tests for HyperDataset.connect() and ingest()."""

    def test_connect_returns_instance(self, dataset_env):
        """connect() returns a HyperDataset instance."""
        _, db_path = dataset_env
        ds = HyperDataset.connect(db_path)
        assert isinstance(ds, HyperDataset)

    def test_ingest_returns_count(self, dataset_env):
        """ingest() returns the number of records ingested."""
        data_dir, db_path = dataset_env
        ds = HyperDataset.connect(db_path)
        count = ds.ingest(data_dir)
        assert count == 4  # 2 experiments * 2 samples

    def test_filter_returns_self(self, connected_ds):
        """filter() supports method chaining by returning self."""
        result = connected_ds.filter("voltage > 100")
        assert result is connected_ds


class TestHyperDatasetToDaft:
    """Tests for to_daft()."""

    def test_to_daft_returns_dataframe(self, connected_ds):
        """to_daft() returns a Daft DataFrame."""
        df = connected_ds.to_daft()
        assert isinstance(df, daft.DataFrame)

    def test_to_daft_with_filter(self, connected_ds):
        """to_daft() after filter() returns a valid DataFrame."""
        df = connected_ds.filter("voltage > 100").to_daft()
        result = df.collect()
        assert len(result) >= 0

    def test_to_daft_collectable(self, connected_ds):
        """DataFrame from to_daft() can be collected with expected columns."""
        df = connected_ds.to_daft()
        result = df.collect()
        assert "id" in result.column_names
        assert "tensor" in result.column_names
        assert len(result) > 0


class TestHyperDatasetTorchDataloader:
    """Tests for to_torch_dataloader() — streaming via Daft IterableDataset."""

    def test_dataloader_yields_batches(self, connected_ds):
        """to_torch_dataloader() yields batches containing tensor data."""
        loader = connected_ds.to_torch_dataloader(batch_size=2)
        batch = next(iter(loader))
        # Streaming dataloader yields dicts {"id": ..., "tensor": ...}
        assert isinstance(batch, dict)
        assert "tensor" in batch

    def test_dataloader_tensor_shapes(self, connected_ds):
        """Tensor shapes from the dataloader have consistent trailing dims."""
        loader = connected_ds.to_torch_dataloader(batch_size=2)
        batch = next(iter(loader))
        tensor = batch["tensor"]
        # Each tensor element is a (chunk_rows, 32, 32) chunk; trailing dims are 32×32
        assert tensor.ndim >= 2
        assert tensor.shape[-2:] == (32, 32)

    def test_dataloader_iterates_fully(self, connected_ds):
        """Can iterate through the entire dataloader without errors."""
        loader = connected_ds.to_torch_dataloader(batch_size=4)
        total = 0
        for batch in loader:
            assert "tensor" in batch
            total += 1
        assert total > 0


class TestEndToEnd:
    """End-to-end pipeline test."""

    def test_full_pipeline(self, dataset_env):
        """Connect -> ingest -> filter -> to_daft -> collect -> to_torch works end-to-end."""
        data_dir, db_path = dataset_env
        ds = HyperDataset.connect(db_path)
        count = ds.ingest(data_dir)
        assert count == 4

        # Unfiltered
        df = ds.to_daft()
        result = df.collect()
        assert len(result) > 0

        # Filtered
        df_filtered = ds.filter("voltage > 100").to_daft()
        result_filtered = df_filtered.collect()
        assert len(result_filtered) >= 0

        # DataLoader (streaming)
        loader = ds.to_torch_dataloader(batch_size=2)
        batch = next(iter(loader))
        assert "tensor" in batch
        assert batch["tensor"].dtype == torch.float32


class TestErrorPaths:
    """Tests for error handling."""

    def test_to_daft_no_match_raises(self, connected_ds):
        """to_daft() raises RuntimeError when filter matches nothing."""
        # voltage is 100-300, so > 9999 will never match
        with pytest.raises(RuntimeError, match="No Zarr stores matched"):
            connected_ds.filter("voltage > 9999").to_daft()

    def test_to_daft_before_ingest_raises(self, dataset_env):
        """to_daft() on an empty index raises RuntimeError."""
        _, db_path = dataset_env
        ds = HyperDataset.connect(db_path)
        with pytest.raises(RuntimeError, match="No Zarr stores matched"):
            ds.to_daft()
