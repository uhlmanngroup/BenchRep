"""Configuration-built Composite model runtime."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict
import pickle
from typing import Any, TYPE_CHECKING
import warnings

import lightning as L
import torch
from torch import nn

from benchrep.architecture.composite_model_roles import (
    TENSOR_STRUCTURE_BY_ROLE,
    TensorStructure,
)
from benchrep.architecture.data.datasets import validate_sample_metadata
from benchrep.architecture.losses.base import LossTerm
from benchrep.architecture.models.utils import validate_loss_weights
from benchrep.interfaces.contracts import CompositePredictionOutput, PredictionMetadata

if TYPE_CHECKING:
    from benchrep.assembly.resolvers.composite_model_resolver import (
        CompositeModelAssemblyStepSpec,
        CompositeModelSpec,
    )
    from benchrep.assembly.resolvers.loss_resolver import LossSpec


class CompositeModel(L.LightningModule):
    """Execute a resolved Composite model assembly graph.

    The builder instantiates each configured architecture component exactly
    once and supplies it under its component ID. Assembly steps may invoke the
    same component ID repeatedly, preserving parameter sharing.

    The resolved model specification defines architecture assembly and tensor
    bindings. Resolved loss specifications independently define loss identities
    and runtime wiring.

    Parameters
    ----------
    model_spec
        Resolved declarations and assembly wiring produced by configuration resolution.
    loss_specs
        Resolved loss identities and tensor bindings.
    components_by_id
        Instantiated modules keyed by the component IDs in model_spec. Reusing an ID shares its parameters.
    losses_by_role
        Role-to-loss-ID mappings of instantiated LossTerm objects.
    optimizer_factory
        Callable receiving model parameters and returning a PyTorch optimizer.
    lr_scheduler_factory
        Optional callable receiving that optimizer and returning a Lightning scheduler configuration.
    """

    def __init__(
        self,
        *,
        model_spec: CompositeModelSpec,
        loss_specs: tuple[LossSpec, ...],
        components_by_id: dict[str, nn.Module],
        losses_by_role: dict[str, dict[str, LossTerm]],
        optimizer_factory: Callable[
            [Iterable[nn.Parameter]],
            torch.optim.Optimizer,
        ],
        lr_scheduler_factory: (
                Callable[[torch.optim.Optimizer], dict[str, Any]] | None
        ) = None,
    ) -> None:
        super().__init__()

        self.gradient_norm_inspector = None

        _validate_components_match_spec(
            model_spec=model_spec,
            components_by_id=components_by_id,
        )
        _validate_loss_terms_match_specs(
            loss_specs=loss_specs,
            losses_by_role=losses_by_role,
        )

        validate_loss_weights(losses_by_role)

        self.model_spec = model_spec
        self.loss_specs = loss_specs
        # Use the first declared sample image as the batch-size reference
        # for tensor validation and Lightning logging.
        self._sample_image_input_name = (
            _get_sample_image_input_name(model_spec)
        )
        self.components_by_id = nn.ModuleDict(components_by_id)
        self.optimizer_factory = optimizer_factory
        self.lr_scheduler_factory = lr_scheduler_factory

        # Register loss modules by role so any learnable loss parameters
        # participate in optimization, device movement, and checkpointing.
        loss_term_dicts_by_role: dict[str, nn.ModuleDict] = {}

        for loss_role, loss_terms in losses_by_role.items():
            if loss_terms:
                loss_term_dicts_by_role[loss_role] = nn.ModuleDict(
                    loss_terms
                )

        self.losses_by_role = nn.ModuleDict(
            loss_term_dicts_by_role
        )

        # Capture architecture provenance only if conversion and
        # serialization succeed.
        try:
            model_spec_metadata = asdict(model_spec)
            pickle.dumps(model_spec_metadata)
        except Exception as exc:
            warnings.warn(
                "Skipping composite model-spec hyperparameters: "
                f"{type(exc).__name__}: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
        else:
            self.save_hyperparameters({
                "model_spec": model_spec_metadata,
            })

    def forward(
        self,
        model_inputs: Mapping[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Execute the resolved assembly graph and return its declared outputs.

        Parameters
        ----------
        model_inputs
            Mapping from names in the expects declaration to batched tensors.
            Inputs and component results are checked against their declared structures.

        Returns
        -------
        dict[str, torch.Tensor]
            Tensors keyed by produces names. Steps run in dependency order;
            repeated references to a component ID use the same module instance.
        """

        _validate_model_inputs(
            model_spec=self.model_spec,
            model_inputs=model_inputs,
        )

        model_batch_size = model_inputs[
            self._sample_image_input_name
        ].shape[0]

        model_output: dict[str, torch.Tensor] = {}

        # Structure: {dependency_level: (assembly_step_spec, ...)}.
        # The resolver grouped assembly steps by dependency level. Execute
        # levels in order so every model output exists before it is consumed.
        for dependency_level in sorted(
            self.model_spec.assembly_steps_by_dependency_level
        ):
            assembly_steps = (
                self.model_spec.assembly_steps_by_dependency_level[
                    dependency_level
                ]
            )

            # Each assembly_step is a CompositeModelAssemblyStepSpec
            # dataclass with the fields: step_id, component_id,
            # inputs_from_model_inputs, inputs_from_model_outputs, and
            # results_to_model_outputs.
            for assembly_step in assembly_steps:
                component_inputs: dict[str, torch.Tensor] = {}

                # Get this component's inputs from model inputs declared
                # under `expects`.
                for (
                    component_forward_parameter_name,
                    model_input_name,
                ) in assembly_step.inputs_from_model_inputs.items():
                    component_inputs[component_forward_parameter_name] = (
                        model_inputs[model_input_name]
                    )

                # Get this component's inputs from model outputs declared
                # under `produces`.
                for (
                    component_forward_parameter_name,
                    model_output_name,
                ) in assembly_step.inputs_from_model_outputs.items():
                    component_inputs[component_forward_parameter_name] = (
                        model_output[model_output_name]
                    )

                component = self.components_by_id[
                    assembly_step.component_id
                ]

                # Inputs from `expects` are available in model_inputs. Inputs
                # from `produces` are available because their components ran
                # in earlier dependency levels.
                runtime_result = component(**component_inputs)

                # Check the returned tensor or mapping, including its declared
                # structure and batch size, then bind it under `produces`.
                assembly_step_model_outputs = (
                    _validate_and_bind_assembly_step_result(
                        assembly_step=assembly_step,
                        runtime_result=runtime_result,
                        model_spec=self.model_spec,
                        expected_batch_size=model_batch_size,
                    )
                )
                model_output.update(assembly_step_model_outputs)

        return model_output

    def training_step(
        self,
        batch: Mapping[str, Any],
        batch_idx: int,
    ) -> torch.Tensor:
        """Compute and log the weighted training objective for a declared batch.

        Returns a scalar tensor. Ordinary losses receive their resolved tensor
        bindings; custom objectives receive the full batch and model-output mappings.
        """
        return self._compute_loss_step(
            batch,
            stage="train",
            batch_index=batch_idx,
        )

    def validation_step(
        self,
        batch: Mapping[str, Any],
        batch_idx: int,
    ) -> torch.Tensor:
        """Compute and log the weighted validation objective for a declared batch.

        Returns a scalar tensor. Ordinary losses receive their resolved tensor
        bindings; custom objectives receive the full batch and model-output mappings.
        """
        return self._compute_loss_step(
            batch,
            stage="val",
        )

    def test_step(
        self,
        batch: Mapping[str, Any],
        batch_idx: int,
    ) -> torch.Tensor:
        """Compute and log the weighted test objective for a declared batch.

        Returns a scalar tensor. Ordinary losses receive their resolved tensor
        bindings; custom objectives receive the full batch and model-output mappings.
        """
        return self._compute_loss_step(
            batch,
            stage="test",
        )

    def predict_step(
            self,
            batch: Mapping[str, Any],
            batch_idx: int,
    ) -> CompositePredictionOutput:
        """Return every declared input, output, and batch-metadata field."""

        model_inputs, batch_metadata = extract_composite_batch_fields(
            batch=batch,
            model_spec=self.model_spec,
        )

        model_outputs = self(model_inputs)

        return CompositePredictionOutput(
            model_inputs=model_inputs,
            model_outputs=model_outputs,
            batch_metadata=batch_metadata,
        )

    def configure_optimizers(
            self,
    ) -> torch.optim.Optimizer | dict[str, Any]:
        """Create the optimizer and optional Lightning scheduler configuration from their factories.
        """
        optimizer = self.optimizer_factory(self.parameters())

        if self.lr_scheduler_factory is None:
            return optimizer

        return {
            "optimizer": optimizer,
            "lr_scheduler": self.lr_scheduler_factory(optimizer),
        }

    def _compute_loss_step(
        self,
        batch: Mapping[str, Any],
        *,
        stage: str,
        batch_index: int | None = None,
    ) -> torch.Tensor:
        """Execute the model and calculate every configured loss term."""

        # Check that the batch contains all declared fields, then extract
        # the model inputs declared under `expects`.
        model_inputs, _ = extract_composite_batch_fields(
            batch=batch,
            model_spec=self.model_spec,
        )
        model_output = self(model_inputs)

        sample_image = model_inputs[self._sample_image_input_name]

        batch_size = sample_image.shape[0]
        total_loss: torch.Tensor | None = None

        # self.loss_specs is a flat tuple containing one LossSpec for every
        # configured loss across all roles. Each spec contains the loss role,
        # resolved identity, and resolved wiring.
        #
        # Instantiated loss modules are stored under:
        # losses_by_role[loss_role][loss_id].
        for loss_spec in self.loss_specs:
            loss_role = loss_spec.loss_role
            loss_id = loss_spec.loss_id

            loss_term = _get_loss_term(
                losses_by_role=self.losses_by_role,
                loss_role=loss_role,
                loss_id=loss_id,
            )

            loss_runtime_inputs: dict[str, Any] = {}

            # Get this loss module's inputs from `model_inputs`, a flat mapping
            # containing only the tensors declared under `expects`, including
            # those retrieved from the batch's nested metadata field.
            for (
                loss_forward_parameter_name,
                model_input_name,
            ) in loss_spec.inputs_from_model_inputs.items():
                loss_runtime_inputs[loss_forward_parameter_name] = (
                    model_inputs[model_input_name]
                )

            # Get this loss module's inputs from model outputs declared
            # under `produces`.
            for (
                loss_forward_parameter_name,
                model_output_name,
            ) in loss_spec.inputs_from_model_outputs.items():
                loss_runtime_inputs[loss_forward_parameter_name] = (
                    model_output[model_output_name]
                )

            # Custom objectives receive the complete, original batch (including
            # nested metadata and undeclared fields) and the model output mapping
            # instead of individually wired tensors.
            for (
                loss_forward_parameter_name,
                context_source,
            ) in loss_spec.context_inputs.items():
                if context_source == "batch":
                    loss_runtime_inputs[loss_forward_parameter_name] = batch
                elif context_source == "model_output":
                    loss_runtime_inputs[loss_forward_parameter_name] = model_output
                else:
                    raise RuntimeError(
                        f"Composite loss term "
                        f"{loss_spec.loss_id!r} declares "
                        f"unsupported context source "
                        f"{context_source!r}."
                    )

            raw_loss = loss_term.loss(**loss_runtime_inputs)
            raw_loss = _validate_scalar_loss_result(
                raw_loss,
                loss_role=loss_spec.loss_role,
                loss_id=loss_spec.loss_id,
            )

            effective_weight = loss_term.effective_weight(
                epoch=self.current_epoch,
                step=self.global_step,
            )

            if stage == "train" and self.gradient_norm_inspector is not None:
                assert batch_index is not None
                self.gradient_norm_inspector.inspect_loss(
                    self,
                    loss_role=loss_spec.loss_role,
                    loss_id=loss_spec.loss_id,
                    raw_loss=raw_loss,
                    effective_weight=effective_weight,
                    batch_index=batch_index,
                )

            weighted_loss = effective_weight * raw_loss

            if total_loss is None:
                total_loss = weighted_loss
            else:
                total_loss = total_loss + weighted_loss

            self.log(
                f"losses/{stage}/{loss_spec.loss_role}/"
                f"{loss_spec.loss_id}",
                raw_loss,
                on_step=stage == "train",
                on_epoch=True,
                prog_bar=False,
                batch_size=batch_size,
            )

            self.log(
                f"losses/{stage}/{loss_spec.loss_role}/"
                f"{loss_spec.loss_id}_weighted",
                weighted_loss,
                on_step=stage == "train",
                on_epoch=True,
                prog_bar=False,
                batch_size=batch_size,
            )

            self.log(
                f"loss_weights/{stage}/{loss_spec.loss_role}/"
                f"{loss_spec.loss_id}",
                effective_weight,
                on_step=stage == "train",
                on_epoch=stage != "train",
                prog_bar=False,
                batch_size=batch_size,
            )

        if total_loss is None:
            raise RuntimeError(
                "CompositeModel cannot calculate a loss because no resolved "
                "loss specifications were provided."
            )

        self.log(
            f"losses/{stage}/total_weighted_loss",
            total_loss,
            on_step=stage == "train",
            on_epoch=True,
            prog_bar=True,
            batch_size=batch_size,
        )

        return total_loss


def _validate_components_match_spec(
    *,
    model_spec: CompositeModelSpec,
    components_by_id: dict[str, nn.Module],
) -> None:
    """Validate that every resolved component was built exactly once."""

    expected_component_ids = set(model_spec.components_by_id)
    received_component_ids = set(components_by_id)

    missing_component_ids = sorted(
        expected_component_ids - received_component_ids
    )
    unexpected_component_ids = sorted(
        received_component_ids - expected_component_ids
    )

    if not missing_component_ids and not unexpected_component_ids:
        return

    problems: list[str] = []

    if missing_component_ids:
        problems.append(
            f"missing component IDs {missing_component_ids}"
        )

    if unexpected_component_ids:
        problems.append(
            f"unexpected component IDs {unexpected_component_ids}"
        )

    raise ValueError(
        "CompositeModel components do not match the resolved model "
        f"specification: {'; '.join(problems)}."
    )


def _validate_loss_terms_match_specs(
    *,
    loss_specs: tuple[LossSpec, ...],
    losses_by_role: dict[str, dict[str, LossTerm]],
) -> None:
    """Validate that every resolved loss was instantiated exactly once."""

    expected_loss_ids = {
        (
            loss_spec.loss_role,
            loss_spec.loss_id,
        )
        for loss_spec in loss_specs
    }

    received_loss_ids = {
        (loss_role, loss_id)
        for loss_role, loss_terms in losses_by_role.items()
        for loss_id in loss_terms
    }

    missing_loss_ids = sorted(
        expected_loss_ids - received_loss_ids
    )
    unexpected_loss_ids = sorted(
        received_loss_ids - expected_loss_ids
    )

    if not missing_loss_ids and not unexpected_loss_ids:
        return

    problems: list[str] = []

    if missing_loss_ids:
        problems.append(
            f"missing losses {missing_loss_ids}"
        )

    if unexpected_loss_ids:
        problems.append(
            f"unexpected losses {unexpected_loss_ids}"
        )

    raise ValueError(
        "CompositeModel loss terms do not match the resolved loss "
        f"specifications: {'; '.join(problems)}."
    )


def _validate_model_inputs(
    *,
    model_spec: CompositeModelSpec,
    model_inputs: Mapping[str, torch.Tensor],
) -> None:
    """Validate inputs supplied to one Composite forward pass."""

    if not isinstance(model_inputs, Mapping):
        raise TypeError(
            "CompositeModel.forward() expects a mapping from declared "
            "model input names to tensors, got "
            f"{type(model_inputs).__name__}."
        )

    expected_model_input_names = set(
        model_spec.declarations.model_input_roles_by_name
    )
    received_model_input_names = set(model_inputs)

    missing_model_input_names = sorted(
        expected_model_input_names - received_model_input_names,
        key=repr,
    )
    unexpected_model_input_names = sorted(
        received_model_input_names - expected_model_input_names,
        key=repr,
    )

    if missing_model_input_names or unexpected_model_input_names:
        problems: list[str] = []

        if missing_model_input_names:
            problems.append(
                f"missing model inputs {missing_model_input_names}"
            )

        if unexpected_model_input_names:
            problems.append(
                f"unexpected model inputs {unexpected_model_input_names}"
            )

        raise ValueError(
            "CompositeModel.forward() inputs do not match the resolved "
            f"model declarations: {'; '.join(problems)}."
        )

    for model_input_name, model_input in model_inputs.items():
        if not isinstance(model_input, torch.Tensor):
            raise TypeError(
                f"Composite model input {model_input_name!r} must be a "
                f"torch.Tensor, got {type(model_input).__name__}."
            )

    sample_image_input_name = _get_sample_image_input_name(
        model_spec
    )
    sample_image = model_inputs[sample_image_input_name]
    sample_image_role = (
        model_spec.declarations.model_input_roles_by_name[
            sample_image_input_name
        ]
    )
    sample_image_structure = TENSOR_STRUCTURE_BY_ROLE[
        sample_image_role
    ]

    expected_batch_size = _validate_batched_tensor_structure(
        tensor=sample_image,
        tensor_structure=sample_image_structure,
        tensor_description=(
            f"Composite model input {sample_image_input_name!r}"
        ),
    )

    for model_input_name, model_input in model_inputs.items():
        if model_input_name == sample_image_input_name:
            continue

        model_input_role = (
            model_spec.declarations.model_input_roles_by_name[
                model_input_name
            ]
        )
        model_input_structure = TENSOR_STRUCTURE_BY_ROLE[
            model_input_role
        ]

        _validate_batched_tensor_structure(
            tensor=model_input,
            tensor_structure=model_input_structure,
            tensor_description=(
                f"Composite model input {model_input_name!r}"
            ),
            expected_batch_size=expected_batch_size,
        )


def _validate_and_bind_assembly_step_result(
    *,
    assembly_step: CompositeModelAssemblyStepSpec,
    runtime_result: Any,
    model_spec: CompositeModelSpec,
    expected_batch_size: int,
) -> dict[str, torch.Tensor]:
    """Validate one component result and bind it to model-output names."""

    result_bindings = assembly_step.results_to_model_outputs

    if isinstance(result_bindings, str):
        if not isinstance(runtime_result, torch.Tensor):
            raise TypeError(
                f"Composite assembly step {assembly_step.step_id!r} "
                f"invokes component ID "
                f"{assembly_step.component_id!r}, which must return one "
                "torch.Tensor according to its resolved contract; got "
                f"{type(runtime_result).__name__}."
            )

        model_output_name = result_bindings
        model_output_role = (
            model_spec.declarations.model_output_roles_by_name[
                model_output_name
            ]
        )
        model_output_structure = TENSOR_STRUCTURE_BY_ROLE[
            model_output_role
        ]

        _validate_batched_tensor_structure(
            tensor=runtime_result,
            tensor_structure=model_output_structure,
            tensor_description=(
                f"Composite model output {model_output_name!r}"
            ),
            expected_batch_size=expected_batch_size,
        )

        return {
            model_output_name: runtime_result,
        }

    if not isinstance(runtime_result, Mapping):
        raise TypeError(
            f"Composite assembly step {assembly_step.step_id!r} invokes "
            f"component ID {assembly_step.component_id!r}, which must "
            "return a mapping according to its resolved contract; got "
            f"{type(runtime_result).__name__}."
        )

    expected_result_keys = set(result_bindings)
    received_result_keys = set(runtime_result)

    missing_result_keys = sorted(
        expected_result_keys - received_result_keys,
        key=repr,
    )
    unexpected_result_keys = sorted(
        received_result_keys - expected_result_keys,
        key=repr,
    )

    if missing_result_keys or unexpected_result_keys:
        problems: list[str] = []

        if missing_result_keys:
            problems.append(
                f"missing result keys {missing_result_keys}"
            )

        if unexpected_result_keys:
            problems.append(
                f"unexpected result keys {unexpected_result_keys}"
            )

        raise ValueError(
            f"Composite assembly step {assembly_step.step_id!r} returned "
            "a mapping that does not match its resolved runtime-result "
            f"contract: {'; '.join(problems)}."
        )

    model_outputs_from_assembly_step: dict[
        str,
        torch.Tensor,
    ] = {}

    for result_key, model_output_name in result_bindings.items():
        result_tensor = runtime_result[result_key]

        if not isinstance(result_tensor, torch.Tensor):
            raise TypeError(
                f"Composite assembly step {assembly_step.step_id!r} "
                f"returned {result_key!r} as "
                f"{type(result_tensor).__name__}; every mapped runtime "
                "result must be a torch.Tensor."
            )

        model_output_role = (
            model_spec.declarations.model_output_roles_by_name[
                model_output_name
            ]
        )
        model_output_structure = TENSOR_STRUCTURE_BY_ROLE[
            model_output_role
        ]

        _validate_batched_tensor_structure(
            tensor=result_tensor,
            tensor_structure=model_output_structure,
            tensor_description=(
                f"Composite model output {model_output_name!r}"
            ),
            expected_batch_size=expected_batch_size,
        )

        model_outputs_from_assembly_step[
            model_output_name
        ] = result_tensor

    return model_outputs_from_assembly_step


def _get_sample_image_input_name(
    model_spec: CompositeModelSpec,
) -> str:
    """Return the first declared sample image as the batch-size reference."""

    sample_image_input_names = [
        model_input_name
        for model_input_name, model_input_role
        in model_spec.declarations.model_input_roles_by_name.items()
        if model_input_role == "sample_image"
    ]

    if not sample_image_input_names:
        raise ValueError(
            "CompositeModel requires at least one declared model input "
            "with role 'sample_image'."
        )

    return sample_image_input_names[0]


def extract_composite_batch_fields(
    *,
    batch: Mapping[str, Any],
    model_spec: CompositeModelSpec,
    inputs_only: bool = False,
) -> tuple[dict[str, torch.Tensor], PredictionMetadata]:
    """Extract declared model inputs and prediction annotations from a batch.

    Resolve fields by name across the top-level batch and its optional
    ``metadata`` mapping. Field names must be unique across both locations,
    and image-valued inputs must reside at the top level.

    Return two flat dictionaries containing the tensors declared under
    ``expects`` and the annotations declared under ``batch_metadata``,
    respectively. The original batch retains its structure and remains
    available to custom objectives, including any undeclared fields.

    When ``inputs_only=True``, skip annotation extraction and return an
    empty second dictionary. This supports Torchview graph generation,
    which requires only the inputs to ``forward()``.
    """

    if not isinstance(batch, Mapping):
        raise TypeError(
            "CompositeModel expects each batch to be a mapping, got "
            f"{type(batch).__name__}."
        )

    metadata = validate_sample_metadata(batch)
    fields = {**batch, **metadata}
    fields.pop("metadata", None)

    declarations = model_spec.declarations
    input_roles = declarations.model_input_roles_by_name
    metadata_roles = {} if inputs_only else declarations.batch_metadata_roles_by_name
    required_names = input_roles.keys() | metadata_roles.keys()
    missing_batch_field_names = sorted(required_names - fields.keys())

    if missing_batch_field_names:
        raise KeyError(
            "CompositeModel batch is missing declared fields "
            f"{missing_batch_field_names}. Available batch fields: "
            f"{tuple(fields)}."
        )

    model_inputs: dict[str, torch.Tensor] = {}

    for model_input_name, role in input_roles.items():
        if TENSOR_STRUCTURE_BY_ROLE[role] == "image" and model_input_name in metadata:
            raise ValueError(
                f"Composite image input {model_input_name!r} must be a top-level "
                "batch field. Transform pipelines only operate on top-level images."
            )

        model_input = fields[model_input_name]

        if not isinstance(model_input, torch.Tensor):
            raise TypeError(
                f"Composite model input {model_input_name!r} must be a "
                f"torch.Tensor, got {type(model_input).__name__}."
            )

        model_inputs[model_input_name] = model_input

    batch_metadata = {name: fields[name] for name in metadata_roles}
    return model_inputs, batch_metadata


def _validate_scalar_loss_result(
        raw_loss: Any,
        *,
        loss_role: str,
        loss_id: str,
) -> torch.Tensor:
    """Validate the runtime result returned by one loss component."""

    loss_description = (
        f"Composite {loss_role.replace('_', ' ')} loss "
        f"{loss_id!r}"
    )

    if not isinstance(raw_loss, torch.Tensor):
        raise TypeError(
            f"{loss_description} must return a torch.Tensor, got "
            f"{type(raw_loss).__name__}."
        )

    if raw_loss.ndim != 0:
        raise ValueError(
            f"{loss_description} must return a scalar tensor, got shape "
            f"{tuple(raw_loss.shape)}."
        )

    return raw_loss


def _validate_batched_tensor_structure(
    *,
    tensor: torch.Tensor,
    tensor_structure: TensorStructure,
    tensor_description: str,
    expected_batch_size: int | None = None,
) -> int:
    """Validate one tensor's batched runtime structure."""

    tensor_shape = tuple(tensor.shape)

    if tensor_structure == "scalar":
        structure_is_valid = (
            tensor.ndim == 1
            or (
                tensor.ndim == 2
                and tensor.shape[1] == 1
            )
        )
        expected_shape_description = "[batch] or [batch, 1]"

    elif tensor_structure == "vector":
        structure_is_valid = tensor.ndim == 2
        expected_shape_description = "[batch, features]"

    elif tensor_structure == "image":
        structure_is_valid = tensor.ndim == 4
        expected_shape_description = "[batch, channels, height, width]"

    else:
        raise RuntimeError(
            f"Unsupported Composite tensor structure "
            f"{tensor_structure!r}."
        )

    if not structure_is_valid:
        raise ValueError(
            f"{tensor_description} has structure "
            f"{tensor_structure!r}, so its runtime shape must follow "
            f"{expected_shape_description}; got shape {tensor_shape}."
        )

    batch_size = tensor.shape[0]

    if (
        expected_batch_size is not None
        and batch_size != expected_batch_size
    ):
        raise ValueError(
            f"{tensor_description} has batch size {batch_size}, but the "
            f"Composite model sample input has batch size "
            f"{expected_batch_size}."
        )

    return batch_size


def _get_loss_term(
    *,
    losses_by_role: nn.ModuleDict,
    loss_role: str,
    loss_id: str,
) -> LossTerm:
    """Retrieve one instantiated weighted loss term."""

    loss_terms_for_role = losses_by_role[loss_role]

    if not isinstance(loss_terms_for_role, nn.ModuleDict):
        raise RuntimeError(
            f"CompositeModel loss role {loss_role!r} does not contain "
            "a registered ModuleDict."
        )

    loss_term = loss_terms_for_role[loss_id]

    if not isinstance(loss_term, LossTerm):
        raise RuntimeError(
            f"CompositeModel loss {loss_id!r} under role "
            f"{loss_role!r} is not a LossTerm."
        )

    return loss_term