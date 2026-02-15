"""HyperData Local MVP - Zarr + LanceDB + Daft integration for local-first AI data management."""

from hyperdata.client import HyperDataset
from hyperdata.index_layer import MetadataIndex
from hyperdata.mock_storage import generate_zarr_dataset
from hyperdata.zarr_source import HyperZarrSource

__all__ = [
    "HyperDataset",
    "MetadataIndex",
    "generate_zarr_dataset",
    "HyperZarrSource",
]
