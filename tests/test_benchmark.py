"""Performance benchmarks for HyperData components.

Uses small data (~2MB) for CI-friendly execution.
Compares native Python loop + zarr.load vs HyperZarrSource.
"""

import os
import time

import numpy as np
import pytest
import zarr

from hyperdata.mock_storage import generate_zarr_dataset
from hyperdata.zarr_source import HyperZarrSource


@pytest.fixture
def benchmark_dataset(tmp_path):
    """Generate a dataset sized for benchmarking (~2MB per store, 5 stores)."""
    data_dir = str(tmp_path / "bench_raw")
    paths = generate_zarr_dataset(
        data_dir,
        num_experiments=5,
        samples_per_exp=1,
        shape=(20, 64, 64),
        chunks=(10, 64, 64),
    )
    zarr_paths = [os.path.join(p, "sample.zarr") for p in paths]
    return zarr_paths


def _baseline_read(zarr_paths: list[str]) -> list[np.ndarray]:
    """Baseline: native Python for-loop + zarr array reading."""
    results = []
    for zp in zarr_paths:
        arr = zarr.open(zp, mode="r")
        data = np.asarray(arr[:])
        results.append(data)
    return results


def _hyperdata_read(zarr_paths: list[str]) -> int:
    """HyperData: read via HyperZarrSource + Daft collect."""
    source = HyperZarrSource(zarr_paths)
    df = source.read()
    result = df.collect()
    return len(result)


class TestBenchmarkBaseline:
    """Verify baseline reading works correctly."""

    def test_baseline_reads_all_data(self, benchmark_dataset):
        """Baseline reads all Zarr stores without error."""
        results = _baseline_read(benchmark_dataset)
        assert len(results) == 5
        for arr in results:
            assert arr.shape == (20, 64, 64)
            assert arr.dtype == np.float32


class TestBenchmarkHyperData:
    """Verify HyperData reading works correctly."""

    def test_hyperdata_reads_all_data(self, benchmark_dataset):
        """HyperData reads all stores and returns rows."""
        row_count = _hyperdata_read(benchmark_dataset)
        # 5 stores, each with shape (20,64,64) chunked at (10,64,64) -> 2 chunks each -> 10 rows
        assert row_count == 10


class TestBenchmarkComparison:
    """Compare baseline vs HyperData performance."""

    def test_timing_comparison(self, benchmark_dataset):
        """Run both methods and report timings (informational, no strict assertion).

        We don't strictly assert HyperData is faster on tiny data since the Daft
        overhead may dominate.  This test exists to verify both paths work and to
        provide timing data when run with ``-v -s``.
        """
        # Warm-up
        _baseline_read(benchmark_dataset)
        _hyperdata_read(benchmark_dataset)

        # Baseline timing
        t0 = time.perf_counter()
        for _ in range(3):
            _baseline_read(benchmark_dataset)
        baseline_time = (time.perf_counter() - t0) / 3

        # HyperData timing
        t0 = time.perf_counter()
        for _ in range(3):
            _hyperdata_read(benchmark_dataset)
        hyperdata_time = (time.perf_counter() - t0) / 3

        print(f"\n  Baseline avg:   {baseline_time:.4f}s")
        print(f"  HyperData avg:  {hyperdata_time:.4f}s")
        print(f"  Ratio (HD/BL):  {hyperdata_time / baseline_time:.2f}x")

        # Both should complete without error; timing is informational
        assert baseline_time > 0
        assert hyperdata_time > 0


@pytest.mark.skipif(
    not pytest.importorskip("pytest_benchmark", reason="pytest-benchmark not installed"),
    reason="pytest-benchmark not installed",
)
class TestPytestBenchmark:
    """Optional pytest-benchmark integration."""

    def test_baseline_benchmark(self, benchmark_dataset, benchmark):
        """Benchmark baseline reading with pytest-benchmark."""
        benchmark(_baseline_read, benchmark_dataset)

    def test_hyperdata_benchmark(self, benchmark_dataset, benchmark):
        """Benchmark HyperData reading with pytest-benchmark."""
        benchmark(_hyperdata_read, benchmark_dataset)
