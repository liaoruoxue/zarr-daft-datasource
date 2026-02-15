"""Module 1: Mock Storage Layer.

Generates synthetic 3D Zarr datasets simulating electron microscopy image stacks,
with accompanying metadata JSON files.

Directory structure produced:
    {base_dir}/exp_{date}/sample_{id}.zarr
    {base_dir}/exp_{date}/metadata.json
"""

from __future__ import annotations

import json
import os
import random
import uuid
from datetime import datetime, timedelta

import numpy as np
import zarr


OPERATORS = ["Alice", "Bob", "Charlie", "Diana"]


def generate_single_zarr(
    path: str,
    shape: tuple[int, ...] = (50, 256, 256),
    chunks: tuple[int, ...] = (10, 256, 256),
    metadata: dict | None = None,
) -> dict:
    """Generate a single Zarr store with random data and a metadata JSON sidecar.

    Parameters
    ----------
    path : str
        Directory where ``sample.zarr`` and ``metadata.json`` will be written.
    shape : tuple[int, ...]
        Shape of the generated array.
    chunks : tuple[int, ...]
        Chunk shape for the Zarr store.
    metadata : dict | None
        Metadata to write.  If *None*, random metadata is generated.

    Returns
    -------
    dict
        The metadata that was written.
    """
    os.makedirs(path, exist_ok=True)

    zarr_path = os.path.join(path, "sample.zarr")
    arr = zarr.open(zarr_path, mode="w", shape=shape, chunks=chunks, dtype="float32")
    arr[:] = np.random.rand(*shape).astype(np.float32)

    if metadata is None:
        metadata = {
            "sample_id": str(uuid.uuid4())[:8],
            "voltage": random.randint(100, 300),
            "operator": random.choice(OPERATORS),
            "acquisition_time": datetime.now().isoformat(),
        }

    meta_path = os.path.join(path, "metadata.json")
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)

    return metadata


def generate_zarr_dataset(
    base_dir: str,
    num_experiments: int = 3,
    samples_per_exp: int = 2,
    shape: tuple[int, ...] = (50, 256, 256),
    chunks: tuple[int, ...] = (10, 256, 256),
) -> list[str]:
    """Generate a multi-experiment Zarr dataset.

    Parameters
    ----------
    base_dir : str
        Root directory (e.g. ``./data/raw``).
    num_experiments : int
        Number of experiment folders to create.
    samples_per_exp : int
        Number of samples inside each experiment.
    shape, chunks
        Forwarded to :func:`generate_single_zarr`.

    Returns
    -------
    list[str]
        List of absolute paths to the generated sample directories.
    """
    os.makedirs(base_dir, exist_ok=True)
    base_date = datetime.now()
    generated: list[str] = []

    for exp_idx in range(num_experiments):
        exp_date = base_date - timedelta(days=30 * exp_idx)
        exp_name = f"exp_{exp_date.strftime('%Y_%m')}"
        if exp_idx > 0 and exp_name == f"exp_{base_date.strftime('%Y_%m')}":
            exp_name = f"exp_{exp_date.strftime('%Y_%m')}_{exp_idx}"

        for sample_idx in range(samples_per_exp):
            sample_dir = os.path.join(base_dir, exp_name, f"sample_{sample_idx}")
            metadata = {
                "sample_id": f"{exp_name}_s{sample_idx}",
                "voltage": random.randint(100, 300),
                "operator": random.choice(OPERATORS),
                "acquisition_time": exp_date.isoformat(),
            }
            generate_single_zarr(
                sample_dir, shape=shape, chunks=chunks, metadata=metadata
            )
            generated.append(os.path.abspath(sample_dir))

    return generated
