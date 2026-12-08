# Training and optimization

Config-built Autoencoder, VAE, and Composite models share the same optimizer setup. Each returns a scalar training loss, while Lightning's automatic optimization handles backward computation and parameter updates. A whole-model runtime override owns its `configure_optimizers()` implementation instead.

## Configure the optimizer

The `optimizer` section selects a registered optimizer and supplies its constructor arguments:

```yaml
optimizer:
  name: adamw
  params:
    lr: 0.001
    weight_decay: 0.01
```

The built-in choices include Adam, AdamW, and SGD. Their `params` follow the selected PyTorch constructor. [`inspect_registry("optimizer", "adamw")`][benchrep.inspect_registry] exposes that signature; the [component catalogue](../../reference/components.md#catalogue-optimizer) lists registered names and aliases.

The concrete BenchRep models pass `self.parameters()` to the optimizer. This includes registered architecture modules and any learnable modules inside their loss terms. A whole-model [runtime override](../workflows/overrides.md#supply-an-implementation) owns its optimizer setup instead; the ordinary `optimizer` section is bypassed along with model construction.

## Schedule the learning rate

An optional `optimizer.lr_scheduler` changes the optimizer's learning rate during training:

```yaml
optimizer:
  name: adam
  params:
    lr: 0.001
  lr_scheduler:
    name: cosine_annealing
    params:
      T_max: 50
    interval: epoch
    frequency: 1
```

`params` configures the scheduler itself; `interval` and `frequency` control when Lightning advances it. With `interval: epoch`, `frequency: 1` advances it after each epoch. With `interval: step`, it advances after optimizer updates, subject to Lightning's frequency check.

!!! note "Frequency with gradient accumulation"
    For step-based scheduling, Lightning checks `frequency` against the training batch index and skips updates while accumulating gradients. It is therefore not a counter of completed optimizer steps. Use `frequency: 1` to advance after each optimizer update; [loss-weight schedules](../models/loss-weight-schedules.md#choose-the-position) use `global_step` directly and have different timing semantics.

A metric-driven scheduler such as `reduce_on_plateau` also requires `monitor`, for example `losses/val/total_weighted_loss`. The metric must exist when the scheduler runs; coordinate its frequency with validation. Its monitor is independent of checkpointing and early stopping.

Learning-rate scheduling and [loss-weight scheduling](../models/loss-weight-schedules.md) solve different problems. The former changes parameter-update behavior; the latter changes each objective's contribution to the total loss. See the [training schema](../../reference/schemas/training.md) and [scheduler catalogue](../../reference/components.md#catalogue-lr_scheduler) for supported settings and implementations.

## Configure the training loop

The `trainer` section forwards declared settings and additional non-null arguments to Lightning's Trainer:

```yaml
trainer:
  max_epochs: 50
  accelerator: auto
  devices: 1
  precision: 32-true
  accumulate_grad_batches: 2
  gradient_clip_val: 1.0
```

BenchRep reserves `default_root_dir`, `logger`, `callbacks`, and `enable_checkpointing`. Configure their supported equivalents through `run`, `logger`, `checkpointing`, `early_stopping`, and `additional_callbacks`. These controls let BenchRep keep artifacts and callbacks consistent with the run's records.

The training workflow calls `Trainer.fit()`, which performs training and any configured validation. It does not run a separate test loop. For held-out assessment, run [prediction](../prediction/index.md) on the intended dataset and then [evaluation](../evaluation/index.md).

## Implementation: constructing optimizers at the right time

`build_optimizer_factory()` captures the registered optimizer constructor and its parameters. If configured, `build_lr_scheduler_factory()` does the same for the scheduler. The model stores these factories and calls them later from `configure_optimizers()`, when its parameters and then the optimizer are available.

The scheduler factory validates its constructor arguments, checks that the resulting scheduler belongs to the supplied optimizer, and returns Lightning's scheduler settings. `ReduceLROnPlateau` additionally requires a monitor. See the [optimizer builder](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/assembly/builders/optimizer_builder.py) for both factories.

`build_trainer()` combines the loop settings with BenchRep's logger and callbacks, then the workflow calls `Trainer.fit()`. Lightning handles accumulation, clipping, and optimizer stepping around the model's hooks. See the [Trainer builder](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/assembly/builders/trainer_builder.py), and the [canonical](../models/canonical.md#implementation) and [composite](../models/composite.md#implementation) implementations for the model-side computation.
