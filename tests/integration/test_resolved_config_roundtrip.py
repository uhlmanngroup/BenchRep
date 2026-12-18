from __future__ import annotations

from pathlib import Path

import torch
import pytest
import yaml

from benchrep.assembly.config import load_yaml
from benchrep.assembly.resolvers import (
    resolve_evaluation_config,
    resolve_prediction_config,
    resolve_training_config,
)
from benchrep.assembly.schemas import (
    TrainingConfigContext,
    PredictionConfigContext,
    EvaluationConfigContext,
    parse_evaluation_config,
    parse_prediction_config,
    parse_training_config,
    TrainingDataModuleConfig,
)
from benchrep.interfaces.model_families import AUTOENCODER_FAMILY, VAE_FAMILY
from benchrep.records.configs import save_config_yaml


CONFIG_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "configs"
TRAINING_CONTEXT = TrainingConfigContext(external_model=False, external_datamodule=False)
PREDICTION_CONTEXT = PredictionConfigContext(
    model_family=VAE_FAMILY,
    training_manifest_path_overridden=False,
)
EVALUATION_CONTEXT = EvaluationConfigContext(prediction_manifest_path_overridden=False)


def test_training_resolved_config_roundtrip_materializes_benchrep_decisions(
    tmp_path: Path,
) -> None:
    """A resolved training config should be idempotent under re-resolution."""
    raw_config = load_yaml(CONFIG_DIR / "training_tiny_synthetic_ae.yaml")
    raw_config["datamodule"]["pin_memory"] = "auto"
    raw_config["checkpointing"]["monitor"] = None
    raw_config["checkpointing"]["save_top_k"] = 3

    config = parse_training_config(raw_config, context=TRAINING_CONTEXT)

    first = resolve_training_config(
        config,
        model_family=AUTOENCODER_FAMILY,
    )

    assert first.training_config.datamodule is not None
    assert (
        first.training_config.datamodule.pin_memory
        == torch.cuda.is_available()
    )
    assert first.training_config.checkpointing.save_top_k == 0

    resolved_path = _save_resolved_config(
        tmp_path / "training",
        first.training_config,
    )
    replay_config = parse_training_config(load_yaml(resolved_path), context=TRAINING_CONTEXT)

    second = resolve_training_config(
        replay_config,
        model_family=AUTOENCODER_FAMILY,
    )

    assert _config_dump(second.training_config) == _config_dump(
        first.training_config
    )
    assert second.run_identity == first.run_identity
    assert second.model_family == first.model_family
    assert second.model_source == first.model_source
    assert second.datamodule_source == first.datamodule_source


def test_prediction_resolved_config_roundtrip_materializes_inheritance(
    tmp_path: Path,
) -> None:
    """Inherited prediction values become explicit without changing behavior."""
    training_config = _resolved_vae_training_config()
    training_manifest_path = _write_training_manifest(
        tmp_path,
        training_config=training_config,
    )

    raw_config = load_yaml(CONFIG_DIR / "prediction_tiny_synthetic.yaml")
    raw_config["source"]["training_manifest_path"] = str(
        training_manifest_path
    )
    raw_config["dataset"] = None
    raw_config["transform_pipelines"] = None
    raw_config["data"]["batch_size"] = None
    raw_config["data"]["num_workers"] = None
    raw_config["inference"]["seed"] = None
    raw_config["inference"]["seed_workers"] = None
    raw_config["inference"]["deterministic"] = None
    raw_config["inference"]["float32_matmul_precision"] = None
    raw_config["inference"]["canonical_vae_reconstruction_latent_source"] = None
    raw_config["exports"]["reconstructions"]["seed"] = None

    config = parse_prediction_config(raw_config, context=PREDICTION_CONTEXT)

    first = resolve_prediction_config(
        config,
        model_family=VAE_FAMILY,
    )

    assert first.inherited_config_fields == frozenset(
        {
            "dataset",
            "transform_pipelines",
            "data.batch_size",
            "data.num_workers",
            "inference.seed",
            "inference.seed_workers",
            "inference.deterministic",
            "inference.float32_matmul_precision",
            "exports.reconstructions.seed",
        }
    )
    assert first.canonical_vae_reconstruction_latent_source == "mean"

    resolved_path = _save_resolved_config(
        tmp_path / "prediction",
        first.prediction_config,
    )
    replay_config = parse_prediction_config(load_yaml(resolved_path), context=PREDICTION_CONTEXT)

    second = resolve_prediction_config(
        replay_config,
        model_family=VAE_FAMILY,
    )

    # The replay no longer inherits these values: they are explicit in the
    # resolved config. The effective configuration and runtime choices must
    # nevertheless be identical.
    assert second.inherited_config_fields == frozenset()
    assert _config_dump(second.prediction_config) == _config_dump(
        first.prediction_config
    )
    assert second.run_identity == first.run_identity
    assert second.checkpoint_path == first.checkpoint_path
    assert second.dataset_config == first.dataset_config
    assert second.transform_pipeline_configs == first.transform_pipeline_configs
    assert first.transform_pipeline_source == "training_config"
    assert second.transform_pipeline_source == "prediction_config"
    assert second.datamodule_config == first.datamodule_config
    assert second.batch_size == first.batch_size
    assert second.num_workers == first.num_workers
    assert second.trainer_config == first.trainer_config
    assert second.max_batches == first.max_batches
    assert second.seed == first.seed
    assert second.seed_workers == first.seed_workers
    assert (
        second.float32_matmul_precision
        == first.float32_matmul_precision
    )
    assert (
        second.canonical_vae_reconstruction_latent_source
        == first.canonical_vae_reconstruction_latent_source
    )
    assert second.export_spec == first.export_spec


def test_evaluation_resolved_config_roundtrip_materializes_inputs_and_inheritance(
    tmp_path: Path,
) -> None:
    """Resolved evaluation inputs replay the same effective evaluation plan."""
    prediction_manifest_path = _write_prediction_manifest(tmp_path)

    raw_config = load_yaml(CONFIG_DIR / "evaluation_tiny_synthetic.yaml")
    raw_config["source"]["prediction_manifest_path"] = str(
        prediction_manifest_path
    )
    raw_config["source"]["anndata_path"] = None
    raw_config["source"]["reconstructions_path"] = None
    raw_config["reconstruction"]["n_examples"] = None

    # Exercise stable resolver-owned defaults that intentionally remain
    # sentinels in the public config rather than being materialized.
    raw_config["reductions"]["pca"]["enabled"] = None
    raw_config["metrics"]["clustering"]["internal"]["enabled"] = None
    raw_config["metrics"]["predictability"]["targets"]["label"]["cv"][
        "method"
    ] = None
    raw_config["metrics"]["predictability"]["targets"]["label"]["tuning"][
        "scoring"
    ] = None
    raw_config["plots"]["params"]["color_by"] = None

    config = parse_evaluation_config(raw_config, context=EVALUATION_CONTEXT)

    first = resolve_evaluation_config(config)

    assert first.inherited_config_fields == frozenset(
        {
            "run.output_root",
            "source.anndata_path",
            "source.reconstructions_path",
            "reconstruction.n_examples",
        }
    )
    assert first.evaluation_config.source.anndata_path is not None
    assert first.evaluation_config.source.reconstructions_path is not None
    assert first.evaluation_config.run.output_root == (
        tmp_path / "outputs"
    ).resolve()
    assert first.evaluation_config.reconstruction.n_examples == 8

    resolved_path = _save_resolved_config(
        tmp_path / "evaluation",
        first.evaluation_config,
    )
    replay_config = parse_evaluation_config(load_yaml(resolved_path), context=EVALUATION_CONTEXT)

    second = resolve_evaluation_config(replay_config)

    assert second.inherited_config_fields == frozenset()
    assert _config_dump(second.evaluation_config) == _config_dump(
        first.evaluation_config
    )
    assert second.run_identity == first.run_identity
    assert second.step_spec == first.step_spec

    assert (
            second.input_spec.prediction_manifest_path
            == first.input_spec.prediction_manifest_path
    )

    first_anndata = first.input_spec.anndata
    second_anndata = second.input_spec.anndata

    assert first_anndata is not None
    assert second_anndata is not None
    assert second_anndata.path == first_anndata.path

    first_reconstructions = first.input_spec.reconstructions
    second_reconstructions = second.input_spec.reconstructions

    assert first_reconstructions is not None
    assert second_reconstructions is not None
    assert (
            second_reconstructions.bundle_dir
            == first_reconstructions.bundle_dir
    )
    assert (
            second_reconstructions.input_path
            == first_reconstructions.input_path
    )
    assert (
            second_reconstructions.reconstruction_path
            == first_reconstructions.reconstruction_path
    )
    assert (
            second_reconstructions.observations_path
            == first_reconstructions.observations_path
    )
    assert (
            second_reconstructions.metadata_path
            == first_reconstructions.metadata_path
    )
    assert (
            second_reconstructions.n_examples
            == first_reconstructions.n_examples
    )


def _resolved_vae_training_config():
    raw_config = load_yaml(CONFIG_DIR / "training_tiny_synthetic_vae.yaml")
    raw_config["datamodule"]["pin_memory"] = "auto"
    raw_config["checkpointing"]["monitor"] = None
    raw_config["checkpointing"]["save_top_k"] = 3
    raw_config["transform_pipelines"] = [
        {
            "steps": [
                {
                    "name": "to_dtype",
                    "apply_to": ["validation"],
                    "params": {
                        "dtype": "float32",
                        "scale": False,
                    },
                },
            ],
        },
    ]

    config = parse_training_config(raw_config, context=TRAINING_CONTEXT)
    run_spec = resolve_training_config(
        config,
        model_family=VAE_FAMILY,
    )
    return run_spec.training_config


def _write_training_manifest(
    tmp_path: Path,
    *,
    training_config,
) -> Path:
    training_dir = tmp_path / "training_source"
    checkpoint_dir = training_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True)

    checkpoint_path = checkpoint_dir / "last.ckpt"
    checkpoint_path.touch()

    config_dir = training_dir / "records" / "configs"
    resolved_config_path = _save_resolved_config(
        config_dir,
        training_config,
    )

    output_dir = tmp_path / "outputs" / "training" / "source_run"
    manifest_path = training_dir / "training_manifest.yaml"

    _write_yaml(
        manifest_path,
        {
            "stage": "training",
            "status": "completed",
            "run": {
                "run_name": "source_run",
                "output_dir": str(output_dir),
            },
            "construction": {
                "config": {
                    "run_reconstructable_from_resolved_config": True,
                },
                "model": {
                    "source": "config",
                    "family": "vae",
                    "class_name": "VAE",
                    "config_reconstructable": True,
                },
                "datamodule": {
                    "source": "config",
                    "class_name": "BenchRepDataModule",
                    "config_reconstructable": True,
                },
            },
            "records": {
                "resolved_config_path": str(resolved_config_path),
            },
            "checkpoints": {
                "checkpoint_dir": str(checkpoint_dir),
                "best_checkpoint_path": str(checkpoint_path),
                "last_checkpoint_path": str(checkpoint_path),
            },
            "appendix": {
                "resolved_config": load_yaml(resolved_config_path),
            },
        },
    )

    return manifest_path


def _write_prediction_manifest(tmp_path: Path) -> Path:
    prediction_output_dir = (
        tmp_path / "outputs" / "prediction" / "source_run"
    )
    prediction_output_dir.mkdir(parents=True)

    anndata_path = (
        prediction_output_dir / "anndata" / "anndata.h5ad"
    )
    anndata_path.parent.mkdir(parents=True)
    anndata_path.touch()

    pair_id = "x_reconstruction"
    bundle_dir = (
        prediction_output_dir
        / "reconstructions"
        / pair_id
    )
    bundle_dir.mkdir(parents=True)

    input_path = bundle_dir / "input.pt"
    reconstruction_path = bundle_dir / "reconstruction.pt"
    observations_path = bundle_dir / "obs.pt"
    metadata_path = (
        bundle_dir / "reconstruction_export_metadata.pt"
    )

    for path in (
        input_path,
        reconstruction_path,
        observations_path,
        metadata_path,
    ):
        path.touch()

    manifest_path = (
        prediction_output_dir / "prediction_manifest.yaml"
    )
    _write_yaml(
        manifest_path,
        {
            "stage": "prediction",
            "status": "completed",
            "run": {
                "run_name": "source_run",
                "output_dir": str(prediction_output_dir),
            },
            "exports": {
                "anndata": {
                    "path": str(anndata_path),
                },
                "reconstructions": {
                    "pairs": {
                        pair_id: {
                            "input": "x",
                            "reconstruction": "reconstruction",
                            "n_examples_exported": 8,
                            "paths": {
                                "bundle_dir": str(bundle_dir),
                                "input": str(input_path),
                                "reconstruction": str(
                                    reconstruction_path
                                ),
                                "observations": str(
                                    observations_path
                                ),
                                "metadata": str(metadata_path),
                            },
                        },
                    },
                },
            },
            "summary": {
                "model_name": "vae",
                "model_class": "VAE",
                "model_architecture": {
                    "encoder": "mlp",
                    "decoder": "mlp",
                },
            },
            "appendix": {
                "training_manifest": {
                    "appendix": {
                        "resolved_config": {
                            "run": {
                                "run_name_prefix": "integration_test",
                            },
                        },
                    },
                },
            },
        },
    )

    return manifest_path


def _save_resolved_config(out_dir: Path, config) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    return save_config_yaml(
        config=config,
        out_dir=out_dir,
        filename="resolved_config.yaml",
    )


def _write_yaml(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(payload, handle, sort_keys=False)


def _config_dump(config) -> dict:
    return config.model_dump(mode="json")


@pytest.mark.parametrize(
    ("prediction_workers", "expected_workers", "expected_prefetch"),
    [
        (None, 2, 3),
        (1, 1, 3),
        (0, 0, None),
    ],
)
def test_prediction_inherits_loader_options_and_adjusts_prefetch(
    tmp_path: Path,
    prediction_workers: int | None,
    expected_workers: int,
    expected_prefetch: int | None,
) -> None:
    training_config = _resolved_vae_training_config().model_copy(
        update={
            "datamodule": TrainingDataModuleConfig(
                num_workers=2,
                persistent_workers=True,
                prefetch_factor=3,
                pin_memory=False,
                dataloader_kwargs={"timeout": 0},
            ),
        },
    )
    manifest_path = _write_training_manifest(
        tmp_path,
        training_config=training_config,
    )

    raw = load_yaml(CONFIG_DIR / "prediction_tiny_synthetic.yaml")
    raw["source"]["training_manifest_path"] = str(manifest_path)
    raw["data"]["num_workers"] = prediction_workers

    run_spec = resolve_prediction_config(
        parse_prediction_config(raw, context=PREDICTION_CONTEXT),
        model_family=VAE_FAMILY,
    )

    effective = run_spec.datamodule_config
    assert effective is not None
    assert effective.num_workers == expected_workers
    assert effective.prefetch_factor == expected_prefetch
    assert effective.persistent_workers == (expected_workers > 0)
    assert effective.dataloader_kwargs == {"timeout": 0}

    # Prediction adjustments must not rewrite the training configuration.
    original = run_spec.training_config.datamodule
    assert original is not None
    assert original.num_workers == 2
    assert original.prefetch_factor == 3
    assert original.persistent_workers is True


@pytest.mark.parametrize(
    "kwargs",
    [
        {"timeout": 5},
        {"multiprocessing_context": "spawn"},
    ],
)
def test_prediction_revalidates_inherited_worker_only_kwargs(
    tmp_path: Path,
    kwargs: dict,
) -> None:
    training_config = _resolved_vae_training_config().model_copy(
        update={
            "datamodule": TrainingDataModuleConfig(
                num_workers=2,
                prefetch_factor=3,
                pin_memory=False,
                dataloader_kwargs=kwargs,
            ),
        },
    )
    manifest_path = _write_training_manifest(
        tmp_path,
        training_config=training_config,
    )

    raw = load_yaml(CONFIG_DIR / "prediction_tiny_synthetic.yaml")
    raw["source"]["training_manifest_path"] = str(manifest_path)
    raw["data"]["num_workers"] = 0

    with pytest.raises(ValueError, match="num_workers"):
        resolve_prediction_config(
            parse_prediction_config(raw, context=PREDICTION_CONTEXT),
            model_family=VAE_FAMILY,
        )
