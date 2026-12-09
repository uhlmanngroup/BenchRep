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

Configure `optimizer.lr_scheduler` with a registered scheduler and its constructor `params`. See [PyTorch’s scheduler documentation](https://docs.pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate) for each built-in implementation’s parameters and behavior:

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

`interval` and `frequency` control when Lightning advances the scheduler. The example advances it after every epoch; `interval: step` schedules updates during the training epoch instead.

!!! note "Frequency with gradient accumulation"
    With `interval: step`, Lightning checks `frequency` against the training batch index, not completed optimizer steps, and skips scheduler updates while accumulating gradients. Use `frequency: 1` to advance after each optimizer update.

`reduce_on_plateau` additionally requires a `monitor`, such as `losses/val/total_weighted_loss`, available whenever it runs. Coordinate scheduling with validation frequency. This monitor is independent of checkpointing and early stopping.

See the [training schema](../../reference/schemas/training.md) for configuration fields and the [scheduler catalogue](../../reference/components.md#catalogue-lr_scheduler) for registered choices. To schedule objective contributions instead, use [loss-weight schedules](../models/loss-weight-schedules.md).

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

BenchRep reserves `default_root_dir`, `logger`, `callbacks`, and `enable_checkpointing`. Configure their supported equivalents through the config sections `run`, `logger`, `checkpointing`, `early_stopping`, and `additional_callbacks`. These controls let BenchRep keep artifacts and callbacks consistent with the run's records.

The training workflow calls `Trainer.fit()`, which performs training and any configured validation. It does not run a separate test loop. For held-out assessment, run [prediction](../prediction/index.md) on the intended dataset and then [evaluation](../evaluation/index.md).

## Implementation: constructing optimizers at the right time

Unlike the other builders in the assembly layer, `build_optimizer_factory()` and `build_lr_scheduler_factory()` capture registered constructors and their parameters and return factories for deferred construction. The model stores these factories and calls them later from `configure_optimizers()`, when its parameters and then the optimizer are available.

`build_lr_scheduler_factory()` validates the constructor arguments before returning the factory. When called, the factory constructs the scheduler, checks that it uses the supplied optimizer, and returns Lightning's scheduler settings. `ReduceLROnPlateau` additionally requires a monitor. See the [optimizer builder](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/assembly/builders/optimizer_builder.py) for both factories.

`build_trainer()` combines the loop settings with BenchRep's logger and callbacks, then the workflow calls `Trainer.fit()`. Lightning handles accumulation, clipping, and optimizer stepping around the model's hooks. See the [Trainer builder](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/assembly/builders/trainer_builder.py), and the [canonical](../models/canonical.md#implementation) and [composite](../models/composite.md#implementation) implementations for the model-side computation.
