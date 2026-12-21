"""Check the dataset used to regenerate the packaged inputs for example 09."""

from importlib import import_module

import pytest
import torch
from torch.utils.data import default_collate


def test_example_09_returns_two_channel_vae_inputs_and_annotations(monkeypatch, tmp_path):
    pytest.importorskip("skimage")
    module = import_module(
        "benchrep.examples.artifact_generation.09_standalone_evaluation_workflow.enriched_mnist"
    )

    class TinyMNIST:
        data = torch.zeros((2, 28, 28), dtype=torch.uint8)
        data[0, 4:24, 12:15] = 255
        data[1, 4:24, 10:17] = 255
        targets = torch.tensor([1, 7])

        def __len__(self):
            return len(self.targets)

    monkeypatch.setattr(module, "MNIST", lambda **kwargs: TinyMNIST())
    dataset = module.EnrichedMNISTDataset(root=str(tmp_path), split="test")
    batch = default_collate([dataset[0], dataset[1]])

    assert batch["x"].shape == (2, 2, 28, 28)
    torch.testing.assert_close(batch["x"], dataset.images)
    assert batch["sample_id"] == ["test_00000", "test_00001"]
    metadata = batch["metadata"]
    assert metadata["digit_label"] == ["1", "7"]
    torch.testing.assert_close(metadata["mean_stroke_width"], dataset.mean_stroke_widths)
    assert metadata["acquisition_batch"] == ["batch_00", "batch_00"]
