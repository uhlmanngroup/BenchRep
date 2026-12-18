"""Trainer setup should isolate prediction and diagnose configuration failures."""

import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from lightning.pytorch.callbacks import Callback

from benchrep.assembly.builders import trainer_builder as builder
from benchrep.assembly.schemas import (
    TrainingAdditionalCallbackConfig,
    TrainingCheckpointConfig,
    TrainingEarlyStoppingConfig,
    TrainingLoggerConfig,
    TrainingTrainerConfig,
)


@pytest.fixture
def options(tmp_path):
    return dict(
        trainer_config=TrainingTrainerConfig(accelerator="cpu", devices=1),
        run_context=SimpleNamespace(output_dir=tmp_path, training_checkpoint_dir=tmp_path / "ckpt"),
        checkpoint_config=TrainingCheckpointConfig(),
    )


def test_training_checks_callbacks_before_starting_lightning(options, monkeypatch):
    trainer = Mock()
    monkeypatch.setattr(builder.L, "Trainer", trainer)
    callback = Callback()
    with pytest.raises(TypeError, match="runtime_callbacks"):
        builder.build_trainer(stage="training", runtime_callbacks=[object()], **options)
    with pytest.raises(ValueError, match="same callback"):
        builder.build_trainer(stage="training", runtime_callbacks=[callback, callback], **options)
    trainer.assert_not_called()
    _, checkpoint, _ = builder.build_trainer(stage="training", runtime_callbacks=[callback], **options)
    callbacks = trainer.call_args.kwargs["callbacks"]
    assert callbacks.count(callback) == 1 and checkpoint in callbacks


def test_training_requires_checkpoint_config(options):
    options["checkpoint_config"] = None
    with pytest.raises(ValueError, match="checkpoint_config"):
        builder.build_trainer(stage="training", **options)


def test_prediction_ignores_training_hooks_and_applies_batch_limit(options, monkeypatch):
    trainer, log = Mock(), Mock()
    monkeypatch.setattr(builder.L, "Trainer", trainer)
    monkeypatch.setattr(builder, "get_run_logger", lambda: log)
    _, checkpoint, early_stopping = builder.build_trainer(
        stage="prediction", max_batches=2, **options,
        logger_config=TrainingLoggerConfig(name="csv"),
        early_stopping_config=TrainingEarlyStoppingConfig(),
        additional_callback_configs=[TrainingAdditionalCallbackConfig(name="timer")],
    )
    params = trainer.call_args.kwargs
    assert checkpoint is early_stopping is None
    assert params["logger"] is False and params["enable_checkpointing"] is False
    assert not params.get("callbacks") and params["limit_predict_batches"] == 2
    for key in ("logger_config", "checkpoint_config", "early_stopping_config", "additional_callback_configs"):
        assert any(key in call.args[0] for call in log.warning.call_args_list)


@pytest.mark.parametrize("name", ["wandb", "mlflow", "tensorboard"])
def test_missing_logger_backend_points_to_its_extra(name, monkeypatch):
    monkeypatch.setattr(builder, "find_spec", lambda module: None)
    with pytest.raises(ModuleNotFoundError, match=rf"benchrep\[{name}\]"):
        builder._build_logger(TrainingLoggerConfig(name=name))


def test_wandb_credential_file_is_validated_before_updating_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("WANDB_API_KEY", "previous")
    path = tmp_path / "key.txt"
    config = TrainingLoggerConfig(name="wandb", wandb_api_key_path=path)
    with pytest.raises(FileNotFoundError, match="credential file"):
        builder._prepare_wandb_api_key(builder.WandbLogger, config)
    path.write_text("  \n", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        builder._prepare_wandb_api_key(builder.WandbLogger, config)
    assert os.environ["WANDB_API_KEY"] == "previous"
    path.write_text("  test-value\n", encoding="utf-8")
    with pytest.raises(ValueError, match="only valid for"):
        builder._build_logger(TrainingLoggerConfig(name="csv", wandb_api_key_path=path))
    builder._prepare_wandb_api_key(builder.WandbLogger, config)
    assert os.environ["WANDB_API_KEY"] == "test-value"


@pytest.mark.parametrize("failure,expected", [(TypeError, TypeError), (OSError, RuntimeError)])
@pytest.mark.parametrize("kind", ["logger", "additional callback", "early stopping"])
def test_constructor_failures_preserve_original_cause(kind, failure, expected, monkeypatch):
    cause = failure("backend failure")

    def broken(**kwargs):
        raise cause

    if kind == "logger":
        monkeypatch.setattr(builder.LOGGERS, "get", lambda name: broken)
        factory = builder._build_logger
        config = TrainingLoggerConfig(name="csv")
    elif kind == "additional callback":
        monkeypatch.setattr(builder.CALLBACKS, "get", lambda name: broken)
        factory = builder._build_additional_callbacks
        config = [TrainingAdditionalCallbackConfig(name="timer")]
    else:
        monkeypatch.setattr(builder, "EarlyStopping", broken)
        factory = builder._build_early_stopping_callback
        config = TrainingEarlyStoppingConfig()
    with pytest.raises(expected, match=kind) as caught:
        factory(config)
    assert caught.value.__cause__ is cause
