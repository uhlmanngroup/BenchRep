# Reproducibility

BenchRep exposes seeding and numerical execution controls and records the runtime environment. These settings support repeatable runs; matching data, implementations, and execution conditions remains necessary.

## Training randomness and numerical settings

The main controls span `reproducibility` and `trainer`:

```yaml
reproducibility:
  seed: 137
  seed_workers: true
  float32_matmul_precision: highest
trainer:
  deterministic: true
  benchmark: false
  precision: 32-true
```

BenchRep calls Lightning's `seed_everything()` before constructing data and models. `seed_workers` enables Lightning's worker-seeding support. The datamodule also uses the resolved seed for its [training/validation split](../data/datamodules.md#dataset-splits-and-validation-subsets).

| Setting | Controls |
| --- | --- |
| `trainer.deterministic` | Lightning/PyTorch deterministic execution |
| `trainer.benchmark` | cuDNN convolution algorithm benchmarking |
| `trainer.precision` | Lightning's numerical precision mode |
| `reproducibility.float32_matmul_precision` | Internal float32 matrix-multiplication precision, without changing tensor dtypes |

See the [training schema](../../reference/schemas/training.md) for accepted values and defaults. These controls do not guarantee identical results across hardware or dependency versions.

!!! warning "Seed before constructing override instances"
    A supplied instance may already have initialized weights or prepared data before workflow seeding occurs. Seed your code before constructing it. Class overrides are constructed after workflow seeding.

## Prediction inherits settings, not random-generator state

With a linked training manifest, prediction can inherit the seed, worker-seeding choice, deterministic setting, and float32 matrix-multiplication precision. It seeds its own execution from these values; it does not restore training's random-generator state.

Reconstruction-example sampling uses a separate local generator whose seed defaults to the resolved prediction seed. See [Export sampling](../prediction/exports.md#choose-which-examples-to-retain) for selection controls.

Data inheritance and model behavior, including VAE latent sampling, are described under [Prediction data and inference settings](../prediction/loading-models.md#choose-inference-data-and-behavior). Prediction does not repeat training's validation split, so inheriting the training seed does not restrict inference to that subset. To predict on the training validation subset, pass `training_result.datamodule.val_dataset` through a prediction datamodule override, as shown in [Tune with Optuna](../../guides/optuna.md#score-the-validation-embeddings).

## Evaluation has component-specific random settings

Evaluation has no single global seed. Stochastic analyses and figure sampling use their own parameters, such as `random_state`, where supported.

See [Reductions and clustering](../evaluation/reductions-clustering.md), [Predictability probes](../evaluation/predictability.md), and [Reconstruction grids](../evaluation/figures.md#reconstruction-grids) for the relevant controls, and the [evaluation schema](../../reference/schemas/evaluation.md) for defaults.

## Runtime-environment records

Each workflow writes `records/metadata/<stage>_runtime_environment.yaml`, containing:

- Requested and effective execution settings, including applicable seeds and Trainer state.
- BenchRep and installed Python package versions, Python version, and operating-system details.
- Hardware and accelerator-stack information.
- BenchRep repository commit, branch, tag, and dirty state when available.

`collect_runtime_environment()` combines environment information with the workflow's execution context; `write_runtime_environment()` writes the record. Collection warnings identify unavailable information. See the [runtime-environment module](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/records/runtime_environment.py).

Use this record alongside resolved configurations and artifact selections to investigate differences between runs. It documents the environment without recreating it. [Manifests and provenance](provenance.md#what-can-be-reconstructed-from-configuration) explains what BenchRep can reconstruct from configuration.