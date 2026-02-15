"""Module 2: Index Layer.

LanceDB-backed metadata engine that maps virtual paths to physical Zarr store
locations and supports filtered queries.
"""

from __future__ import annotations

import json
import os
import uuid

import lancedb


class MetadataIndex:
    """Manage a LanceDB table of Zarr store metadata."""

    TABLE_NAME = "zarr_metadata"

    def __init__(self, db_path: str) -> None:
        os.makedirs(db_path, exist_ok=True)
        self._db = lancedb.connect(db_path)

    def _table_exists(self) -> bool:
        """Check if the metadata table exists."""
        return self.TABLE_NAME in self._db.list_tables().tables

    # ------------------------------------------------------------------
    # Ingest
    # ------------------------------------------------------------------

    def ingest(self, data_dir: str) -> int:
        """Walk *data_dir*, find ``metadata.json`` files, and register the
        associated Zarr stores in LanceDB.

        Returns the number of records ingested.
        """
        records: list[dict] = []

        for root, _dirs, files in os.walk(data_dir):
            if "metadata.json" not in files:
                continue
            meta_path = os.path.join(root, "metadata.json")
            with open(meta_path) as f:
                meta = json.load(f)

            # Locate the .zarr store next to the metadata file
            zarr_dirs = [d for d in os.listdir(root) if d.endswith(".zarr")]
            if not zarr_dirs:
                continue
            zarr_path = os.path.abspath(os.path.join(root, zarr_dirs[0]))

            record = {
                "uuid": str(uuid.uuid4()),
                "virtual_path": _derive_virtual_path(data_dir, root),
                "physical_uri": zarr_path,
                "voltage": int(meta.get("voltage", 0)),
                "operator": str(meta.get("operator", "")),
                "acquisition_time": str(meta.get("acquisition_time", "")),
                "sample_id": str(meta.get("sample_id", "")),
            }
            records.append(record)

        if not records:
            return 0

        if self._table_exists():
            table = self._db.open_table(self.TABLE_NAME)
            table.add(records)
        else:
            self._db.create_table(self.TABLE_NAME, records)

        return len(records)

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def query(self, filter_expr: str) -> list[str]:
        """Return ``physical_uri`` values matching *filter_expr*.

        Example *filter_expr*: ``"voltage > 200"``
        """
        if not self._table_exists():
            return []
        table = self._db.open_table(self.TABLE_NAME)
        rows = table.search().where(filter_expr).to_list()
        return [r["physical_uri"] for r in rows]

    def list_all(self) -> list[dict]:
        """Return every record in the index."""
        if not self._table_exists():
            return []
        table = self._db.open_table(self.TABLE_NAME)
        return table.search().to_list()


def _derive_virtual_path(base_dir: str, sample_dir: str) -> str:
    """Create a human-readable virtual path from the filesystem layout."""
    rel = os.path.relpath(sample_dir, base_dir)
    return "/" + rel.replace(os.sep, "/")
