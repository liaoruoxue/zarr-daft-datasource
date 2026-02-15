"""Module 4: Client API.

Provides the HyperDataset class — a user-friendly SDK that wraps the Index
Layer and Compute Layer into a clean, chainable API for scientists and ML
engineers.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from hyperdata.index_layer import MetadataIndex
from hyperdata.zarr_source import HyperZarrSource

if TYPE_CHECKING:
    import daft
    from torch.utils.data import DataLoader


class HyperDataset:
    """High-level interface for querying and loading Zarr-backed datasets.

    Usage::

        ds = HyperDataset.connect("./data/index")
        ds.ingest("./data/raw")
        df = ds.filter("voltage > 200").to_daft()
        loader = ds.to_torch_dataloader(batch_size=32)
    """

    def __init__(self, index: MetadataIndex) -> None:
        self._index = index
        self._filter_expr: str | None = None

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def connect(cls, db_path: str) -> HyperDataset:
        """Connect to (or create) a LanceDB index at *db_path*."""
        index = MetadataIndex(db_path)
        return cls(index)

    # ------------------------------------------------------------------
    # Ingest
    # ------------------------------------------------------------------

    def ingest(self, data_dir: str) -> int:
        """Ingest Zarr stores from *data_dir* into the index.

        Returns the number of records ingested.
        """
        return self._index.ingest(data_dir)

    # ------------------------------------------------------------------
    # Filter (chainable)
    # ------------------------------------------------------------------

    def filter(self, expr: str) -> HyperDataset:
        """Set a filter expression for subsequent reads.

        Returns *self* so calls can be chained::

            ds.filter("voltage > 200").to_daft()
        """
        self._filter_expr = expr
        return self

    # ------------------------------------------------------------------
    # Daft DataFrame
    # ------------------------------------------------------------------

    def _resolve_paths(self) -> list[str]:
        """Return Zarr physical paths matching the current filter."""
        if self._filter_expr is not None:
            paths = self._index.query(self._filter_expr)
        else:
            rows = self._index.list_all()
            paths = [r["physical_uri"] for r in rows]
        return paths

    def to_daft(self) -> daft.DataFrame:
        """Create a lazy Daft DataFrame backed by :class:`HyperZarrSource`.

        If no filter has been set, all indexed data is included.

        Raises
        ------
        RuntimeError
            If the query returns no matching Zarr stores.
        """
        paths = self._resolve_paths()
        if not paths:
            raise RuntimeError(
                "No Zarr stores matched the query. "
                "Check your filter expression or ingest data first."
            )
        source = HyperZarrSource(paths)
        return source.read()

    # ------------------------------------------------------------------
    # PyTorch DataLoader
    # ------------------------------------------------------------------

    def to_torch_dataloader(self, batch_size: int = 32) -> DataLoader:
        """Create a **streaming** PyTorch DataLoader backed by Daft.

        Uses Daft's built-in ``to_torch_iter_dataset()`` so data is
        produced lazily — only one partition is materialised at a time,
        avoiding full-dataset memory pressure.

        Each item yielded by the underlying ``IterableDataset`` is a dict
        ``{"id": str, "tensor": torch.Tensor}``.  The returned
        ``DataLoader`` wraps this with the requested *batch_size*.

        Raises
        ------
        ImportError
            If ``torch`` is not installed.
        """
        try:
            from torch.utils.data import DataLoader
        except ImportError as exc:
            raise ImportError(
                "PyTorch is required for to_torch_dataloader(). "
                "Install it with: uv add torch"
            ) from exc

        df = self.to_daft()
        iter_ds = df.to_torch_iter_dataset()
        return DataLoader(iter_ds, batch_size=batch_size)
