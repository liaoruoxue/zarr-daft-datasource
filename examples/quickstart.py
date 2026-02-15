"""HyperData quickstart example.

Demonstrates the full data flow:
  1. Generate mock Zarr data
  2. Ingest into LanceDB index
  3. Query and filter
  4. Read via Daft DataFrame
  5. Feed to PyTorch DataLoader

Usage::

    uv run python examples/quickstart.py
"""

import tempfile
from pathlib import Path

from hyperdata import HyperDataset, generate_zarr_dataset


def main() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        data_dir = str(Path(tmpdir) / "raw")
        index_dir = str(Path(tmpdir) / "index")

        # --- Step 1: Generate mock data ---
        print("=== Step 1: Generating mock Zarr datasets ===")
        paths = generate_zarr_dataset(
            data_dir,
            num_experiments=3,
            samples_per_exp=2,
            shape=(50, 128, 128),
            chunks=(10, 128, 128),
        )
        print(f"Generated {len(paths)} samples")

        # --- Step 2: Connect & ingest ---
        print("\n=== Step 2: Ingesting into LanceDB ===")
        ds = HyperDataset.connect(index_dir)
        count = ds.ingest(data_dir)
        print(f"Indexed {count} records")

        # --- Step 3: Query with filter ---
        print("\n=== Step 3: Filtered query (voltage > 100) ===")
        df = ds.filter("voltage > 100").to_daft()
        print("Schema:")
        print(df.schema())
        print("\nPreview:")
        df.show(5)

        # --- Step 4: Read all data ---
        print("\n=== Step 4: Read all data (no filter) ===")
        df_all = ds.filter("voltage >= 100").to_daft()
        collected = df_all.collect()
        print(f"Total rows: {len(collected)}")

        # --- Step 5: PyTorch DataLoader (streaming) ---
        print("\n=== Step 5: PyTorch DataLoader (streaming) ===")
        loader = ds.to_torch_dataloader(batch_size=4)
        for i, batch in enumerate(loader):
            tensor = batch["tensor"]
            print(f"  Batch {i}: tensor shape={tensor.shape}, dtype={tensor.dtype}")
            if i >= 2:
                print("  ...")
                break

        print("\nDone!")


if __name__ == "__main__":
    main()
