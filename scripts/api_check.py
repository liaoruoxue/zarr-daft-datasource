"""Environment & API verification script.

Run this BEFORE writing any business code to confirm that all third-party
library APIs behave as expected.  Catches breaking changes early.

Usage::

    uv run python scripts/api_check.py
"""

from __future__ import annotations

import os
import tempfile

import numpy as np


def check_zarr() -> None:
    import zarr

    tmp = tempfile.mkdtemp()
    zp = os.path.join(tmp, "test.zarr")
    arr = zarr.open(zp, mode="w", shape=(10, 32, 32), chunks=(5, 32, 32), dtype="float32")
    arr[:] = np.random.rand(10, 32, 32).astype(np.float32)
    arr2 = zarr.open(zp, mode="r")
    assert arr2.shape == (10, 32, 32), f"shape mismatch: {arr2.shape}"
    assert hasattr(arr2, "chunks"), "zarr.chunks attribute not available"
    assert tuple(arr2.chunks) == (5, 32, 32), f"chunks mismatch: {arr2.chunks}"
    print(f"  zarr {zarr.__version__}: shape={arr2.shape}, chunks={arr2.chunks}, dtype={arr2.dtype}")


def check_lancedb() -> None:
    import lancedb

    tmp = tempfile.mkdtemp()
    db = lancedb.connect(tmp)

    # Verify list_tables() returns object with .tables attribute
    resp = db.list_tables()
    assert hasattr(resp, "tables"), (
        f"list_tables() returned {type(resp)} without .tables attribute. "
        "API may have changed — use resp.tables instead of resp directly."
    )
    assert "t" not in resp.tables

    db.create_table("t", [{"a": 1, "b": "hello", "c": 3.14}])
    resp2 = db.list_tables()
    assert "t" in resp2.tables, f"'t' not in {resp2.tables}"

    # Verify search + where filter works
    rows = db.open_table("t").search().where("a > 0").to_list()
    assert len(rows) == 1, f"Expected 1 row, got {len(rows)}"

    # Verify list_all (search without filter)
    all_rows = db.open_table("t").search().to_list()
    assert len(all_rows) == 1
    print(f"  lancedb {lancedb.__version__}: list_tables().tables works, search().where() works")


def check_daft() -> None:
    import daft
    from daft import DataType, Schema, Series
    from daft.io.pushdowns import Pushdowns
    from daft.io.source import DataSource, DataSourceTask
    from daft.recordbatch import MicroPartition

    # Tensor type
    t = DataType.tensor(DataType.float32())
    assert "Tensor" in str(t)

    # Series from numpy
    s = Series.from_numpy(np.random.rand(2, 5, 5).astype(np.float32), name="tensor")
    assert "Tensor" in str(s.datatype())

    # MicroPartition.from_pydict with tensor data
    mp = MicroPartition.from_pydict({
        "id": ["a", "b"],
        "tensor": [np.zeros((5, 5), dtype=np.float32), np.ones((5, 5), dtype=np.float32)],
    })
    assert mp is not None

    # DataSource.read() exists
    assert hasattr(DataSource, "read"), "DataSource.read() not found"

    # Pushdowns dataclass
    p = Pushdowns(limit=10, columns=["id"])
    assert p.limit == 10
    assert p.columns == ["id"]

    # DataFrame has to_torch_iter_dataset
    df = daft.from_pydict({"x": [1, 2, 3]})
    assert hasattr(df, "to_torch_iter_dataset"), "to_torch_iter_dataset not available"
    assert hasattr(df, "to_torch_map_dataset"), "to_torch_map_dataset not available"

    print(
        f"  daft {daft.__version__}: DataSource at daft.io.source, "
        f"tensor type={t}, to_torch_iter_dataset available"
    )


def check_torch() -> None:
    import torch

    # from_numpy with writable array
    arr = np.array(np.random.rand(3, 3), dtype=np.float32, copy=True)
    t = torch.from_numpy(arr)
    assert t.shape == (3, 3)
    assert t.dtype == torch.float32

    # DataLoader basics
    from torch.utils.data import DataLoader, IterableDataset

    class _Dummy(IterableDataset):
        def __iter__(self):
            yield {"x": torch.tensor([1.0])}
            yield {"x": torch.tensor([2.0])}

    loader = DataLoader(_Dummy(), batch_size=2)
    batch = next(iter(loader))
    assert "x" in batch
    print(f"  torch {torch.__version__}: from_numpy OK, DataLoader(IterableDataset) OK")


def main() -> None:
    checks = [
        ("Zarr", check_zarr),
        ("LanceDB", check_lancedb),
        ("Daft", check_daft),
        ("PyTorch", check_torch),
    ]

    failures = []
    for name, fn in checks:
        try:
            fn()
        except Exception as e:
            failures.append((name, e))
            print(f"  {name}: FAILED — {e}")

    print()
    if failures:
        print(f"FAILED: {len(failures)} check(s) did not pass:")
        for name, e in failures:
            print(f"  - {name}: {e}")
        raise SystemExit(1)
    else:
        print("All API checks passed. Safe to start development.")


if __name__ == "__main__":
    main()
