# Loss-weight schedules

A loss-weight schedule changes a loss term's contribution as training progresses. For example, you can gradually introduce a VAE's KL term while keeping its reconstruction weight constant. This changes the objective balance independently of any [learning-rate scheduler](../training/optimization.md).

Each scheduled term uses:

```text
effective weight = configured weight × schedule factor
```

The configured `weight` stays unchanged. The schedule supplies a factor based on the current training position, and the model multiplies the raw loss by the resulting effective weight. Without a schedule, the configured weight is used directly.

## Introduce a loss gradually

This canonical VAE fragment increases the KL weight from `0` to `0.001` over epoch indices `0` to `10`:

```yaml
losses:
  reconstruction:
    - name: mse
  regularization:
    - name: gaussian_kl
      weight: 0.001
      weight_schedule:
        name: linear
        interval: epoch
        params:
          start: 0
          end: 10
          start_factor: 0.0
          end_factor: 1.0
```

At epoch index `5`, the factor is `0.5` and the effective KL weight is `0.0005`. At index `10` and thereafter, the weight is `0.001`. Epoch indices start at `0`, so the endpoint is reached in the 11th epoch. The same `weight_schedule` block works for Composite terms without changing their input wiring.

Each loss term can have its own schedule, in any supported role. Factors must be finite and nonnegative, but may exceed `1`. A factor of `0` removes the contribution while retaining the loss computation and logging.

## Choose the position

`interval` determines what the schedule's position means:

| `interval` | Position supplied to the schedule |
| --- | --- |
| `epoch` | Current zero-based epoch index; the default |
| `step` | Number of completed optimizer steps |

With gradient accumulation, multiple batches can use the same step position. Calling a schedule does not advance it: the factor depends on the model's current position, not a separate call counter.

Training and validation use the same loss-weight schedules, evaluated at the current training epoch or optimizer step. Validation does not advance that position, so the weights remain constant throughout each validation run. Scheduling cannot be disabled separately for validation.

The weights can change between validation runs, so the weighted validation total can change even when the raw losses remain unchanged. Keep this distinction in mind when selecting a [checkpoint or early-stopping monitor](../training/callbacks.md).

## Available schedules

| Registered name | Behavior |
| --- | --- |
| [`linear`][benchrep.architecture.losses.weight_schedules.LinearSchedule] | Interpolates linearly between start and end factors |
| [`cosine`][benchrep.architecture.losses.weight_schedules.CosineSchedule] | Uses a half-cosine transition, changing more slowly near the endpoints |
| [`sigmoid`][benchrep.architecture.losses.weight_schedules.SigmoidSchedule] | Uses an S-shaped transition, controlled by `steepness` |
| [`exponential`][benchrep.architecture.losses.weight_schedules.ExponentialSchedule] | Interpolates multiplicatively between strictly positive endpoint factors |
| [`piecewise_constant`][benchrep.architecture.losses.weight_schedules.PiecewiseConstantSchedule] | Holds each milestone's factor until the next milestone |
| [`piecewise_linear`][benchrep.architecture.losses.weight_schedules.PiecewiseLinearSchedule] | Interpolates linearly between consecutive milestones |

The first 4 schedules use `start`, `end`, `start_factor`, and `end_factor`. They can increase or decrease the factor, holding the corresponding endpoint value before and after the transition. `end` must be greater than `start`.

Piecewise schedules take at least 2 `[position, factor]` pairs under `params.milestones`, with strictly increasing positions. They also hold the nearest endpoint factor outside the milestone range.

For example, this schedule rises, holds, then falls:

```yaml
weight_schedule:
  name: piecewise_linear
  interval: epoch
  params:
    milestones: [[0, 0.0], [5, 1.0], [15, 1.0], [20, 0.2]]
```

See the [schedule reference](../../reference/components/schedules.md) for interpolation details and the [training schema](../../reference/schemas/training.md) for parameter constraints. [`inspect_registry("loss_weight_schedule")`][benchrep.inspect_registry] lists registered choices.

## Repeat a schedule

Add `cycle` to repeat a schedule instead of holding its final factor indefinitely:

```yaml
weight_schedule:
  name: linear
  interval: epoch
  params:
    start: 0
    end: 5
    start_factor: 0.0
    end_factor: 1.0
  cycle:
    length: 10
```

Each 10-epoch cycle rises over local positions `0`–`5`, holds at `1` through position `9`, then resets to position `0`. Cycles begin at training position `0`, and their length uses the same units as `interval`.

For built-ins, `end` or the final milestone position must be less than `cycle.length`, so the endpoint is reached before the reset. Repetition can introduce an abrupt change between the final and initial factors.

## Custom schedules

Register a constructor or factory in `LOSS_WEIGHT_SCHEDULES` that returns an object satisfying [`LossWeightSchedule`][benchrep.architecture.losses.weight_schedules.LossWeightSchedule]. This is a protocol: your class does not need to inherit from it, but must provide `factor(position)` returning a finite, nonnegative real number.

**The same position must produce the same factor.** Custom schedules may retain their configuration, but must not advance counters or depend on call history. The interface supplies no model, batch, or validation metrics, so metric-adaptive weighting falls outside this mechanism.

Select the registration through the same `name`, `params`, and `interval` fields; `cycle` can wrap it too. See [Registering components](../extensibility/registration.md) for the registration mechanism.

## Implementation

Schedules follow the [loss construction and execution path](losses.md#implementation). They are evaluated when a loss is computed; no callback mutates the base weight, and no scheduler `step()` call advances their position.

1. **Resolution:** `resolve_loss_weight_schedule()` resolves the registered name and checks the constructor arguments. It returns a `LossWeightScheduleSpec` containing the canonical name, constructor parameters, interval, and optional cycle length, which is attached to the term's `LossSpec`.
2. **Construction:** `build_loss_terms()` calls `_build_loss_weight_schedule()` to instantiate the schedule through its registry. The helper checks that `factor()` accepts a positional argument and, if cycling is configured, wraps the instance in [`CyclicSchedule`][benchrep.architecture.losses.weight_schedules.CyclicSchedule]. The resulting schedule and its interval are stored on the `LossTerm`.
3. **Execution:** the model's `_compute_loss_step()` passes `current_epoch` and `global_step` to [`LossTerm.effective_weight()`][benchrep.architecture.losses.base.LossTerm.effective_weight]. The term selects the configured position, evaluates the factor, and multiplies it by the base weight.

See the [loss resolver](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/assembly/resolvers/loss_resolver.py) and [loss builder](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/assembly/builders/loss_builder.py) for resolution and construction.

The ramp classes share `LinearSchedule.factor()`, which holds the endpoint factors outside the transition and converts positions within it to a fraction between `0` and `1`. Each class applies its interpolation rule to that fraction. Piecewise schedules locate the surrounding milestones and either hold the earlier factor or interpolate between the pair.

`CyclicSchedule.factor()` changes only the supplied position, using `position % length`; it reuses the underlying schedule unchanged. These calculations depend on the supplied position and configured parameters, so repeated calls at the same position return the same factor, including during validation. See the [schedule module](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/architecture/losses/weight_schedules.py) for these implementations.

Before returning an effective weight, `LossTerm` checks that the factor is a finite, nonnegative real scalar and that multiplication by the base weight remains finite. The model logs the effective weight alongside the raw and weighted loss; see [logged contributions](losses.md#identify-and-inspect-contributions).