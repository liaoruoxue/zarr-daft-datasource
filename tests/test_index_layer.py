"""Tests for Module 2: Index Layer."""

import os

import pytest

from hyperdata.index_layer import MetadataIndex
from hyperdata.mock_storage import generate_zarr_dataset


@pytest.fixture
def sample_dataset(tmp_path):
    """Generate a small dataset and return (data_dir, paths)."""
    data_dir = str(tmp_path / "raw")
    paths = generate_zarr_dataset(
        data_dir, num_experiments=2, samples_per_exp=2, shape=(4, 8, 8), chunks=(2, 8, 8)
    )
    return data_dir, paths


@pytest.fixture
def index_with_data(tmp_path, sample_dataset):
    """Return a MetadataIndex that has already ingested the sample dataset."""
    data_dir, paths = sample_dataset
    db_path = str(tmp_path / "test.lancedb")
    idx = MetadataIndex(db_path)
    idx.ingest(data_dir)
    return idx


class TestIngest:
    """Tests for MetadataIndex.ingest()."""

    def test_ingest_record_count(self, tmp_path, sample_dataset):
        """Ingest returns the correct number of records."""
        data_dir, paths = sample_dataset
        db_path = str(tmp_path / "test.lancedb")
        idx = MetadataIndex(db_path)
        count = idx.ingest(data_dir)
        assert count == 4  # 2 experiments * 2 samples

    def test_all_fields_populated(self, index_with_data):
        """Every record has all required fields filled in."""
        records = index_with_data.list_all()
        for r in records:
            assert r["uuid"]
            assert r["virtual_path"]
            assert r["physical_uri"]
            assert r["voltage"] > 0
            assert r["operator"]
            assert r["sample_id"]
            assert r["acquisition_time"]

    def test_physical_uri_points_to_zarr(self, index_with_data):
        """physical_uri values point to existing Zarr stores."""
        records = index_with_data.list_all()
        for r in records:
            assert os.path.exists(r["physical_uri"])
            assert r["physical_uri"].endswith(".zarr")

    def test_empty_directory_ingest(self, tmp_path):
        """Ingesting an empty directory returns 0 and does not crash."""
        empty_dir = str(tmp_path / "empty")
        os.makedirs(empty_dir)
        db_path = str(tmp_path / "test.lancedb")
        idx = MetadataIndex(db_path)
        count = idx.ingest(empty_dir)
        assert count == 0

    def test_virtual_path_format(self, index_with_data):
        """Virtual paths start with / and contain experiment/sample components."""
        records = index_with_data.list_all()
        for r in records:
            assert r["virtual_path"].startswith("/")
            assert "sample_" in r["virtual_path"]


class TestQuery:
    """Tests for MetadataIndex.query()."""

    def test_query_by_voltage(self, tmp_path):
        """Query with voltage filter returns matching records."""
        data_dir = str(tmp_path / "raw")
        # Generate enough samples that at least some will have voltage > 200
        generate_zarr_dataset(
            data_dir, num_experiments=5, samples_per_exp=3, shape=(4, 8, 8), chunks=(2, 8, 8)
        )
        db_path = str(tmp_path / "test.lancedb")
        idx = MetadataIndex(db_path)
        idx.ingest(data_dir)

        all_records = idx.list_all()
        high_voltage = [r for r in all_records if r["voltage"] > 200]

        results = idx.query("voltage > 200")
        assert len(results) == len(high_voltage)
        for uri in results:
            assert os.path.exists(uri)

    def test_query_by_operator(self, tmp_path):
        """Query with operator filter returns correct subset."""
        data_dir = str(tmp_path / "raw")
        generate_zarr_dataset(
            data_dir, num_experiments=5, samples_per_exp=3, shape=(4, 8, 8), chunks=(2, 8, 8)
        )
        db_path = str(tmp_path / "test.lancedb")
        idx = MetadataIndex(db_path)
        idx.ingest(data_dir)

        all_records = idx.list_all()
        alice_records = [r for r in all_records if r["operator"] == "Alice"]

        results = idx.query("operator = 'Alice'")
        assert len(results) == len(alice_records)

    def test_query_empty_index(self, tmp_path):
        """Querying an index that has no table returns empty list."""
        db_path = str(tmp_path / "empty.lancedb")
        idx = MetadataIndex(db_path)
        results = idx.query("voltage > 100")
        assert results == []


class TestListAll:
    """Tests for MetadataIndex.list_all()."""

    def test_list_all_returns_all_records(self, index_with_data):
        """list_all returns every ingested record."""
        records = index_with_data.list_all()
        assert len(records) == 4

    def test_list_all_empty_index(self, tmp_path):
        """list_all on an empty index returns empty list."""
        db_path = str(tmp_path / "empty.lancedb")
        idx = MetadataIndex(db_path)
        records = idx.list_all()
        assert records == []


class TestDuplicateIngest:
    """Tests for ingesting the same data multiple times."""

    def test_double_ingest_doubles_records(self, tmp_path, sample_dataset):
        """Ingesting the same directory twice adds duplicate records."""
        data_dir, _ = sample_dataset
        db_path = str(tmp_path / "dup.lancedb")
        idx = MetadataIndex(db_path)

        count1 = idx.ingest(data_dir)
        count2 = idx.ingest(data_dir)
        assert count1 == 4
        assert count2 == 4

        all_records = idx.list_all()
        assert len(all_records) == 8  # duplicates are added
