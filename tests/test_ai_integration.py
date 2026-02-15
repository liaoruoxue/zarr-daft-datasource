"""AI integration tests for HyperData.

Verifies that data from HyperZarrSource can be consumed by a PyTorch
training loop with a mock model.
"""

import os

import numpy as np
import pytest
import torch
import torch.nn as nn

from hyperdata.mock_storage import generate_zarr_dataset
from hyperdata.zarr_source import HyperZarrSource


@pytest.fixture
def ai_dataset(tmp_path):
    """Generate a small dataset for AI integration tests."""
    data_dir = str(tmp_path / "ai_raw")
    paths = generate_zarr_dataset(
        data_dir,
        num_experiments=2,
        samples_per_exp=2,
        shape=(10, 16, 16),
        chunks=(5, 16, 16),
    )
    zarr_paths = [os.path.join(p, "sample.zarr") for p in paths]
    return zarr_paths


class MockModel(nn.Module):
    """Minimal model that takes flattened tensors and outputs a scalar."""

    def __init__(self, input_dim: int):
        super().__init__()
        self.fc = nn.Linear(input_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class TestTensorExtraction:
    """Test extracting tensors from HyperZarrSource output for PyTorch."""

    def test_collect_tensors(self, ai_dataset):
        """Tensors can be extracted from the Daft DataFrame and converted to torch."""
        source = HyperZarrSource(ai_dataset)
        df = source.read()
        result = df.collect()

        tensors = result.to_pydict()["tensor"]
        assert len(tensors) > 0

        for t in tensors:
            arr = np.asarray(t)
            torch_tensor = torch.from_numpy(arr)
            assert torch_tensor.dtype == torch.float32
            assert torch_tensor.ndim == 3  # (chunk_rows, 16, 16)

    def test_tensor_shapes_consistent(self, ai_dataset):
        """All tensors from the source have consistent trailing dimensions."""
        source = HyperZarrSource(ai_dataset)
        df = source.read()
        result = df.collect()

        tensors = result.to_pydict()["tensor"]
        trailing_shapes = {np.asarray(t).shape[1:] for t in tensors}
        assert len(trailing_shapes) == 1
        assert trailing_shapes.pop() == (16, 16)


class TestMockTrainingLoop:
    """Test a simple PyTorch training loop with HyperData."""

    def test_forward_pass(self, ai_dataset):
        """A forward pass through a mock model succeeds with HyperData tensors."""
        source = HyperZarrSource(ai_dataset)
        df = source.read()
        result = df.collect()

        tensors = result.to_pydict()["tensor"]
        assert len(tensors) > 0

        # Take the first tensor chunk and flatten for a linear model
        sample = np.asarray(tensors[0])
        # shape: (chunk_rows, 16, 16) -> flatten each row
        batch = torch.from_numpy(sample).float()
        batch_flat = batch.view(batch.shape[0], -1)  # (chunk_rows, 256)

        model = MockModel(input_dim=batch_flat.shape[1])
        output = model(batch_flat)

        assert output.shape == (batch_flat.shape[0], 1)
        assert not torch.isnan(output).any()

    def test_backward_pass(self, ai_dataset):
        """A backward pass (gradient computation) succeeds."""
        source = HyperZarrSource(ai_dataset)
        df = source.read()
        result = df.collect()

        tensors = result.to_pydict()["tensor"]
        sample = np.asarray(tensors[0])
        batch = torch.from_numpy(sample).float()
        batch_flat = batch.view(batch.shape[0], -1)

        model = MockModel(input_dim=batch_flat.shape[1])
        criterion = nn.MSELoss()

        output = model(batch_flat)
        target = torch.zeros_like(output)
        loss = criterion(output, target)
        loss.backward()

        # Gradients should be computed
        assert model.fc.weight.grad is not None
        assert model.fc.weight.grad.shape == (1, batch_flat.shape[1])

    def test_multi_batch_training(self, ai_dataset):
        """Multiple batches can be processed sequentially in a training loop."""
        source = HyperZarrSource(ai_dataset)
        df = source.read()
        result = df.collect()

        tensors = result.to_pydict()["tensor"]
        assert len(tensors) >= 2

        flat_dim = np.asarray(tensors[0]).reshape(np.asarray(tensors[0]).shape[0], -1).shape[1]
        model = MockModel(input_dim=flat_dim)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        criterion = nn.MSELoss()

        losses = []
        for t in tensors[:4]:  # Process up to 4 batches
            arr = np.asarray(t)
            batch = torch.from_numpy(arr).float().view(arr.shape[0], -1)
            target = torch.zeros(batch.shape[0], 1)

            optimizer.zero_grad()
            output = model(batch)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

            losses.append(loss.item())

        # All losses should be finite
        assert all(np.isfinite(l) for l in losses)
        assert len(losses) >= 2
