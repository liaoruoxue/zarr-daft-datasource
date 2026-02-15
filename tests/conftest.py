"""Shared pytest fixtures for HyperData tests."""

import tempfile
from pathlib import Path

import pytest


@pytest.fixture
def tmp_data_dir(tmp_path: Path) -> Path:
    """Provide a temporary directory for test data (Zarr stores, LanceDB tables, etc.)."""
    return tmp_path / "test_data"


@pytest.fixture
def tmp_zarr_path(tmp_data_dir: Path) -> Path:
    """Provide a temporary path for a Zarr store."""
    p = tmp_data_dir / "test.zarr"
    p.mkdir(parents=True, exist_ok=True)
    return p


@pytest.fixture
def tmp_lance_path(tmp_data_dir: Path) -> Path:
    """Provide a temporary path for a LanceDB database."""
    p = tmp_data_dir / "test.lancedb"
    p.mkdir(parents=True, exist_ok=True)
    return p
