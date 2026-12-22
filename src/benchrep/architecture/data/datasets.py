"""Shared dataset interface and transform wrapper for BenchRep datasets."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence, Sized
from typing import Any

import torch
from torch.utils.data import Dataset

from benchrep.architecture.data.transforms import TransformPipeline


def validate_sample_metadata(fields: Mapping[str, Any]) -> Mapping[str, Any]:
    """Validate and return the metadata mapping of a sample or collated batch.

    Metadata must be a flat mapping with string keys distinct from all
    top-level field names. Values may not themselves be mappings.

    Returns the original metadata mapping, or an empty dictionary if the
    ``"metadata"`` field is absent. The supplied fields remain unchanged.

    Raises
    ------
    TypeError
        If metadata is not a mapping, contains non-string keys, or
        contains nested mappings.
    ValueError
        If a metadata key also exists at the top level.
    """
    metadata = fields.get("metadata", {})
    if not isinstance(metadata, Mapping):
        raise TypeError(
            f"'metadata' must be a mapping, got {type(metadata).__name__}."
        )

    for name, value in metadata.items():
        if not isinstance(name, str):
            raise TypeError(f"Metadata field names must be strings, got {name!r}.")
        if name in fields:
            raise ValueError(
                f"Field {name!r} appears both at the top level and in 'metadata'. "
                "Use distinct names."
            )
        if isinstance(value, Mapping):
            raise TypeError(
                f"Metadata field {name!r} cannot contain a nested mapping."
            )

    return metadata


class BaseDataset(Dataset[dict[str, Any]], ABC):
    """Base interface for BenchRep-compatible datasets.

    Subclasses follow the standard PyTorch Dataset API and implement
    ``__len__`` and ``__getitem__``. Each sample must be a dictionary
    mapping field names to values.

    Required fields and their interpretation depend on the consuming
    model family. Built-in autoencoders and VAEs require an image tensor
    under ``"x"`` and support additional annotations for prediction export.
    Composite models consume fields declared under ``expects`` and
    ``batch_metadata``. YOYO models define their own batch requirements.

    The optional ``"metadata"`` field is reserved for a flat mapping of
    additional sample annotations. Its keys must be strings distinct from
    all top-level sample keys. Composite models can retrieve non-image
    inputs and prediction annotations from either location. Image inputs
    and transform pipeline fields must remain at the top level.

    Call ``self.validate_sample(sample)`` before returning each sample
    from ``__getitem__`` to validate its structure.

    Notes
    -----
    Decide what one index represents before implementing a built-in dataset.
    For example, two cells cropped from the same image count as two samples.
    Build the selection once during construction and load each sample's data
    in ``__getitem__``. If you expose a ``sample_id``, derive it from the source
    identifiers so it stays stable when the selection changes.

    For 2D microscopy images, return an unbatched ``(C, H, W)`` tensor and
    keep the channel dimension for single-channel data. Configured transform
    pipelines run after retrieval. With default collation, use consistent
    dictionary keys and collatable values across samples, including those
    with missing annotations.
    """

    @abstractmethod
    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        raise NotImplementedError

    @abstractmethod
    def __getitem__(self, index: int) -> dict[str, Any]:
        """Return one sample dictionary with the fields required by the consuming model."""
        raise NotImplementedError

    @staticmethod
    def validate_sample(sample: dict[str, Any]) -> dict[str, Any]:
        """Validate the sample structure and return the original dictionary.

        Checks that the sample is a dictionary and validates its optional
        ``"metadata"`` mapping using ``validate_sample_metadata()``.

        Required fields, tensor shapes, dtypes, and other model-specific
        requirements are left to the dataset and its consumers.

        Subclasses must explicitly call this method to validate samples
        during retrieval.

        Raises
        ------
        TypeError
            If the sample is not a dictionary or its metadata has an
            invalid structure.
        ValueError
            If a metadata key also exists at the top level.
        """

        if not isinstance(sample, dict):
            raise TypeError(
                "Dataset samples must be dictionaries mapping field names "
                f"to values, got {type(sample).__name__}."
            )

        validate_sample_metadata(sample)
        return sample


class TransformedDataset(BaseDataset):
    """Apply ordered, field-routed transform pipelines to dataset samples.

    Each pipeline reads its input from the sample state produced by preceding
    pipelines and assigns its result to its configured output key. Existing
    output fields are overwritten.
    """

    def __init__(
        self,
        dataset: Dataset[dict[str, Any]],
        pipelines: Sequence[TransformPipeline],
    ) -> None:
        super().__init__()

        self.dataset = dataset
        self.pipelines = tuple(pipelines)

    def __len__(self) -> int:
        assert isinstance(self.dataset, Sized)

        return len(self.dataset)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.validate_sample(self.dataset[index])
        transformed_sample = dict(sample)

        for pipeline_index, pipeline in enumerate(self.pipelines):
            input_key = pipeline.input_key
            output_key = pipeline.output_key

            if input_key not in transformed_sample:
                raise KeyError(
                    f"Transform pipeline {pipeline_index} requires input key "
                    f"{input_key!r}, but the current sample does not contain it. "
                    f"Available keys: {tuple(transformed_sample)}."
                )

            input_tensor = transformed_sample[input_key]

            if not isinstance(input_tensor, torch.Tensor):
                raise TypeError(
                    f"Transform pipeline {pipeline_index} input "
                    f"{input_key!r} must be a torch.Tensor, got "
                    f"{type(input_tensor).__name__}."
                )

            if input_key != output_key:
                input_tensor = input_tensor.clone()

            output_tensor = pipeline(input_tensor)

            if not isinstance(output_tensor, torch.Tensor):
                raise TypeError(
                    f"Transform pipeline {pipeline_index} output "
                    f"{output_key!r} must be a torch.Tensor, got "
                    f"{type(output_tensor).__name__}."
                )

            transformed_sample[output_key] = output_tensor

        return self.validate_sample(transformed_sample)
