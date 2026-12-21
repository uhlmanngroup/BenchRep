from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal
import inspect
from importlib.metadata import entry_points
from importlib.util import find_spec

import anndata as ad
import numpy as np
import torch


ArrayLike = np.ndarray | torch.Tensor
PredictabilityTask = Literal["classification", "regression"]


class RecoverableEvaluationStepError(RuntimeError):
    """A known step-local failure that should not stop the evaluation pipeline."""


def load_clustering_plugin(name: str) -> Callable[..., ad.AnnData]:
    """Discover and load an installed clustering plugin by name."""

    plugins = entry_points(group="benchrep.clustering", name=name)

    if not plugins:
        if name == "leiden":
            raise ImportError(
                "The `benchrep-leiden` plugin is not installed. "
                "Run this command in your BenchRep environment.\n"
                'python -m pip install "benchrep-leiden @ '
                'git+https://github.com/uhlmanngroup/benchrep-leiden.git@main"'
            )
        raise ImportError(f"Clustering plugin {name!r} is not installed.")

    if len(plugins) > 1:
        raise RuntimeError(
            f"Multiple clustering plugins registered under {name!r}: "
            f"{[plugin.value for plugin in plugins]}."
        )

    entry_point = next(iter(plugins))

    try:
        runner = entry_point.load()
    except (ImportError, AttributeError) as error:
        raise ImportError(
            f"Could not load clustering plugin {name!r} "
            f"from {entry_point.value!r}: {error}"
        ) from error

    if not callable(runner):
        raise TypeError(
            f"Clustering plugin {name!r} must expose a callable, "
            f"got {type(runner).__name__}."
        )

    return runner


def load_scanpy_backend(*, feature: str) -> Any:
    """Import Scanpy after validating its availability."""

    if find_spec("scanpy") is None:
        raise ImportError(
            f"{feature} requires Scanpy. "
            "Install `benchrep[scverse]` to use this evaluation step."
        )

    try:
        import scanpy
    except ImportError as error:
        raise ImportError(
            f"{feature} requires Scanpy, but Scanpy could not be imported. "
            "Install or repair `benchrep[scverse]`."
        ) from error

    return scanpy


def validate_input_copy(
    method: Literal["pca", "kmeans", "hdbscan"],
    params: Mapping[str, Any],
) -> None:
    """Reject scikit-learn settings that can modify the shared input matrix.

    HDBSCAN computes its own distances from features. Only precomputed
    distances can share storage with ``adata.X``.
    """
    if method == "hdbscan" and params.get("metric") != "precomputed":
        return

    option = "copy_x" if method == "kmeans" else "copy"
    if not params.get(option, True):
        section = "reductions" if method == "pca" else "clustering"
        raise ValueError(
            f"{section}.{method}.params.{option}={params[option]!r} can modify "
            f"adata.X in place. Omit {option} or set it to True."
        )


def validate_adata_x(adata: ad.AnnData) -> None:
    """Validate that adata.X is present and 2D."""

    if adata.X is None:
        raise ValueError("adata.X is required for dimensionality reduction.")

    if adata.X.ndim != 2:
        raise ValueError(f"adata.X must be 2D, got shape {adata.X.shape}.")


def validate_embedding_matrix(
    embeddings: Any,
) -> np.ndarray:
    """Return a validated dense embedding matrix."""

    if hasattr(embeddings, "toarray"):
        embedding_array = np.asarray(embeddings.toarray())
    else:
        embedding_array = np.asarray(to_numpy(embeddings))

    if embedding_array.ndim != 2:
        raise ValueError(
            "Embeddings must have shape (n_samples, n_dimensions), got "
            f"{embedding_array.shape}."
        )

    if embedding_array.shape[0] < 1:
        raise ValueError(
            "Embeddings must contain at least one sample."
        )

    if embedding_array.shape[1] < 1:
        raise ValueError(
            "Embeddings must contain at least one dimension."
        )

    if (
        not np.issubdtype(embedding_array.dtype, np.number)
        or np.issubdtype(embedding_array.dtype, np.complexfloating)
    ):
        raise TypeError(
            "Embeddings must contain real numeric values, got dtype "
            f"{embedding_array.dtype}."
        )

    if not np.isfinite(embedding_array).all():
        raise ValueError(
            "Embeddings contain non-finite values."
        )

    return embedding_array


def validate_obs_key(adata: ad.AnnData, key: str) -> None:
    """Validate that ``key`` exists in ``adata.obs``."""

    if key not in adata.obs.columns:
        raise KeyError(
            f"adata.obs does not contain {key!r}. "
            f"Available columns: {list(adata.obs.columns)}"
        )


def to_numpy(array: ArrayLike) -> np.ndarray:
    """Convert to a CPU NumPy array, preserving shape and promoting bfloat16 to float32."""
    if isinstance(array, torch.Tensor):
        tensor = array.detach().cpu()
        # NumPy cannot represent bfloat16 directly. All its values fit in float32.
        if tensor.dtype == torch.bfloat16:
            tensor = tensor.float()
        return tensor.numpy()

    if isinstance(array, np.ndarray):
        return array

    raise TypeError(
        "Expected a NumPy array or torch.Tensor, "
        f"got {type(array).__name__}."
    )


def validate_metric_params(
    *,
    metric_name: str,
    metric_fn: Any,
    params: Mapping[str, Any],
    metric_kind: str,
) -> None:
    """Validate user-provided metric params against the callable signature."""

    try:
        signature = inspect.signature(metric_fn)
    except (TypeError, ValueError):
        return

    parameters = signature.parameters
    accepts_var_kwargs = any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    )

    if accepts_var_kwargs:
        return

    unsupported_params = [
        param_name for param_name in params if param_name not in parameters
    ]

    if unsupported_params:
        raise ValueError(
            f"Unsupported parameters for {metric_kind} {metric_name!r}: "
            f"{unsupported_params}. Accepted parameters are: {tuple(parameters)}."
        )


def validate_reconstruction_arrays(
    *,
    inputs: ArrayLike,
    reconstructions: ArrayLike,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate reconstruction input/reconstruction array compatibility."""

    input_array = np.asarray(to_numpy(inputs))
    reconstruction_array = np.asarray(to_numpy(reconstructions))

    if input_array.shape != reconstruction_array.shape:
        raise ValueError(
            "inputs and reconstructions must have matching shapes, got "
            f"{input_array.shape} and {reconstruction_array.shape}."
        )

    if input_array.ndim not in {3, 4}:
        raise ValueError(
            "Expected arrays with shape (B, H, W) or (B, C, H, W), got "
            f"{input_array.shape}."
        )

    if (
            not np.issubdtype(input_array.dtype, np.number)
            or np.issubdtype(input_array.dtype, np.complexfloating)
    ):
        raise TypeError(
            f"inputs must contain real numeric values, got dtype "
            f"{input_array.dtype}."
        )

    if (
            not np.issubdtype(reconstruction_array.dtype, np.number)
            or np.issubdtype(
        reconstruction_array.dtype,
        np.complexfloating,
    )
    ):
        raise TypeError(
            "reconstructions must contain real numeric values, got dtype "
            f"{reconstruction_array.dtype}."
        )

    if any(dimension < 1 for dimension in input_array.shape):
        raise ValueError(
            "Reconstruction arrays must not contain empty axes, got shape "
            f"{input_array.shape}."
        )

    if not np.isfinite(input_array).all():
        raise ValueError(
            "Reconstruction inputs must contain only finite values."
        )

    if not np.isfinite(reconstruction_array).all():
        raise ValueError(
            "Reconstructions must contain only finite values."
        )

    with np.errstate(over="ignore", invalid="ignore"):
        input_array = input_array.astype(
            np.float32,
            copy=False,
        )
        reconstruction_array = reconstruction_array.astype(
            np.float32,
            copy=False,
        )

    if not np.isfinite(input_array).all():
        raise ValueError(
            "Reconstruction inputs contain values outside the supported float32 "
            "range."
        )

    if not np.isfinite(reconstruction_array).all():
        raise ValueError(
            "Reconstructions contain values outside the supported float32 range."
        )

    return input_array, reconstruction_array


def ensure_reconstruction_channel_axis(array: np.ndarray) -> np.ndarray:
    """Return reconstruction array with explicit channel axis.

    Converts ``(B, H, W)`` to ``(B, 1, H, W)`` and leaves ``(B, C, H, W)``
    unchanged.
    """

    if array.ndim == 3:
        return array[:, None, :, :]

    if array.ndim == 4:
        return array

    raise ValueError(
        "Expected reconstruction array with shape (B, H, W) or (B, C, H, W), "
        f"got {array.shape}."
    )


def resolve_reconstruction_channel_names(
    *,
    metadata: Mapping[str, Any] | None,
    n_channels: int,
) -> list[str]:
    """Return one unique string key per channel, in image channel order.

    Generate positional names when the metadata omits channel names.
    Per-channel metrics use these keys directly, so duplicates would
    silently replace earlier results.
    """

    metadata = metadata or {}
    channel_names = metadata.get("channel_names")

    if channel_names is None:
        return [f"channel_{index}" for index in range(n_channels)]

    if isinstance(channel_names, (str, bytes, bytearray)) or not isinstance(
        channel_names, (Sequence, np.ndarray)
    ):
        raise TypeError("channel_names must be a sequence of names in channel order.")

    if (isinstance(channel_names, np.ndarray) and channel_names.ndim != 1) or any(
        not np.isscalar(name) for name in channel_names
    ):
        raise ValueError("channel_names must be a one-dimensional sequence of scalar names.")

    channel_names = [str(channel_name) for channel_name in channel_names]

    if len(channel_names) != n_channels:
        raise ValueError(
            f"Expected {n_channels} channel names, got {len(channel_names)}."
        )

    if len(set(channel_names)) != n_channels:
        raise ValueError("channel_names must be unique after conversion to strings.")

    return channel_names


def to_python_scalar(value: Any) -> Any:
    """Convert zero-dimensional array-like values to Python scalars."""

    item = getattr(value, "item", None)

    if callable(item) and getattr(value, "ndim", None) == 0:
        return item()

    return value


def validate_dpi(dpi: int) -> None:
    if not isinstance(dpi, int):
        raise TypeError(
            f"dpi must be an int, got {type(dpi).__name__}."
        )

    if dpi < 72:
        raise ValueError(f"dpi must be >= 72, got {dpi}.")


def prepare_output_path(
    output_path: str | Path,
    *,
    overwrite: bool,
) -> Path:
    output_path = Path(output_path)

    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Output path already exists: {output_path}. "
            "Pass overwrite=True to replace it."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    return output_path