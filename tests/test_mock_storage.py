"""Tests for Module 1: Mock Storage Layer."""

import json
import os

import numpy as np
import pytest
import zarr

from hyperdata.mock_storage import generate_single_zarr, generate_zarr_dataset


class TestGenerateSingleZarr:
    """Tests for generate_single_zarr()."""

    def test_creates_zarr_store(self, tmp_path):
        """Zarr store file is created at the expected path."""
        sample_dir = str(tmp_path / "sample_0")
        generate_single_zarr(sample_dir)

        zarr_path = os.path.join(sample_dir, "sample.zarr")
        assert os.path.exists(zarr_path)

    def test_zarr_shape_and_dtype(self, tmp_path):
        """Zarr store has the requested shape, chunks, and dtype."""
        sample_dir = str(tmp_path / "sample_0")
        shape = (10, 32, 32)
        chunks = (5, 32, 32)
        generate_single_zarr(sample_dir, shape=shape, chunks=chunks)

        arr = zarr.open(os.path.join(sample_dir, "sample.zarr"), mode="r")
        assert arr.shape == shape
        assert arr.chunks == chunks
        assert arr.dtype == np.float32

    def test_zarr_data_is_populated(self, tmp_path):
        """The Zarr array contains non-trivial data (not all zeros)."""
        sample_dir = str(tmp_path / "sample_0")
        generate_single_zarr(sample_dir, shape=(4, 8, 8), chunks=(2, 8, 8))

        arr = zarr.open(os.path.join(sample_dir, "sample.zarr"), mode="r")
        data = np.asarray(arr[:])
        assert data.shape == (4, 8, 8)
        # Random float data should have non-zero values
        assert np.any(data != 0)

    def test_creates_metadata_json(self, tmp_path):
        """A metadata.json sidecar is written next to the Zarr store."""
        sample_dir = str(tmp_path / "sample_0")
        generate_single_zarr(sample_dir)

        meta_path = os.path.join(sample_dir, "metadata.json")
        assert os.path.exists(meta_path)

        with open(meta_path) as f:
            meta = json.load(f)

        assert "sample_id" in meta
        assert "voltage" in meta
        assert "operator" in meta
        assert "acquisition_time" in meta

    def test_auto_generated_metadata_values(self, tmp_path):
        """Auto-generated metadata has valid types and ranges."""
        sample_dir = str(tmp_path / "sample_0")
        meta = generate_single_zarr(sample_dir)

        assert isinstance(meta["sample_id"], str) and len(meta["sample_id"]) > 0
        assert isinstance(meta["voltage"], int)
        assert 100 <= meta["voltage"] <= 300
        assert meta["operator"] in ["Alice", "Bob", "Charlie", "Diana"]
        assert isinstance(meta["acquisition_time"], str)

    def test_custom_metadata(self, tmp_path):
        """User-supplied metadata is written as-is."""
        sample_dir = str(tmp_path / "sample_0")
        custom = {
            "sample_id": "custom_123",
            "voltage": 999,
            "operator": "Eve",
            "acquisition_time": "2025-01-01T00:00:00",
        }
        returned = generate_single_zarr(sample_dir, metadata=custom)

        assert returned == custom

        with open(os.path.join(sample_dir, "metadata.json")) as f:
            on_disk = json.load(f)
        assert on_disk == custom

    def test_different_shapes(self, tmp_path):
        """Zarr store works with various shapes and chunk sizes."""
        for i, (shape, chunks) in enumerate([
            ((20, 64, 64), (10, 64, 64)),
            ((5, 16, 16, 3), (5, 16, 16, 3)),  # 4D
            ((100,), (25,)),  # 1D
        ]):
            sample_dir = str(tmp_path / f"sample_{i}")
            generate_single_zarr(sample_dir, shape=shape, chunks=chunks)
            arr = zarr.open(os.path.join(sample_dir, "sample.zarr"), mode="r")
            assert arr.shape == shape
            assert arr.chunks == chunks


class TestGenerateZarrDataset:
    """Tests for generate_zarr_dataset()."""

    def test_returns_correct_number_of_paths(self, tmp_path):
        """Number of generated sample directories matches num_experiments * samples_per_exp."""
        base = str(tmp_path / "raw")
        paths = generate_zarr_dataset(
            base, num_experiments=2, samples_per_exp=3, shape=(4, 8, 8), chunks=(2, 8, 8)
        )
        assert len(paths) == 6

    def test_directory_structure(self, tmp_path):
        """Each returned path contains sample.zarr and metadata.json."""
        base = str(tmp_path / "raw")
        paths = generate_zarr_dataset(
            base, num_experiments=2, samples_per_exp=2, shape=(4, 8, 8), chunks=(2, 8, 8)
        )
        for p in paths:
            assert os.path.isdir(p)
            assert os.path.exists(os.path.join(p, "sample.zarr"))
            assert os.path.exists(os.path.join(p, "metadata.json"))

    def test_experiment_folder_names(self, tmp_path):
        """Experiment folders follow the exp_YYYY_MM naming convention."""
        base = str(tmp_path / "raw")
        generate_zarr_dataset(
            base, num_experiments=3, samples_per_exp=1, shape=(4, 8, 8), chunks=(2, 8, 8)
        )
        entries = os.listdir(base)
        for entry in entries:
            assert entry.startswith("exp_")

    def test_metadata_fields_populated(self, tmp_path):
        """All metadata.json files have the required fields with correct types."""
        base = str(tmp_path / "raw")
        paths = generate_zarr_dataset(
            base, num_experiments=2, samples_per_exp=2, shape=(4, 8, 8), chunks=(2, 8, 8)
        )
        for p in paths:
            with open(os.path.join(p, "metadata.json")) as f:
                meta = json.load(f)
            assert isinstance(meta["voltage"], int)
            assert isinstance(meta["sample_id"], str)
            assert isinstance(meta["operator"], str)
            assert isinstance(meta["acquisition_time"], str)

    def test_paths_are_absolute(self, tmp_path):
        """All returned paths are absolute."""
        base = str(tmp_path / "raw")
        paths = generate_zarr_dataset(
            base, num_experiments=1, samples_per_exp=2, shape=(4, 8, 8), chunks=(2, 8, 8)
        )
        for p in paths:
            assert os.path.isabs(p)
