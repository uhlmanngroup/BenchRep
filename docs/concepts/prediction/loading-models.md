# Loading models for prediction

Canonical and Composite prediction require a training manifest and checkpoint. BenchRep reconstructs config-built models from the recorded configuration; external canonical models require a supplied implementation. YOYO always requires a model override and can either load a checkpoint or retain the supplied model's current weights.

## Select the training run

Select the training run through `source.training_manifest_path` or `PredictionOverrides.training_manifest_path`; the override takes precedence. The prediction entrypoint must match the family recorded in that manifest.

The resolver reads the training configuration embedded in `appendix.resolved_config`. The separately saved training YAML is retained as a record but is not used for reconstruction.

For config-built models, BenchRep reconstructs the architecture and loss modules before loading the checkpoint. As loss modules can contain trainable parameters saved as part of the model's state, those modules must exist to restore that state, even though prediction does not evaluate the losses. Any external registrations needed for reconstruction must also be available in the prediction process; see [Registries and discovery](../extensibility/discovery.md).

## Select a checkpoint

Example source configuration:

```yaml
source:
  training_manifest_path: outputs/training/my-run/records/metadata/training_manifest.yaml
  checkpoint: best
```

| `checkpoint` | Selection |
| --- | --- |
| `best` | The best checkpoint recorded in the training manifest |
| `last` | The last checkpoint recorded in the training manifest |
| A bare filename ending in `.ckpt` | That file within the training run's checkpoint directory |
| An absolute `.ckpt` path | That explicit checkpoint file |
| `null` (YOYO only) | Retain the supplied model's current weights; a linked manifest can still supply inherited settings |

When `checkpoint` is omitted:

- **Canonical and Composite:** select `best`.
- **YOYO with a manifest:** select the recorded best checkpoint, otherwise the recorded last checkpoint.
- **YOYO without a manifest:** retain the supplied model's current weights.

`best`, `last`, and bare filenames require a linked manifest. Every selected file must exist: a missing recorded best file does not trigger fallback. Explicit `best` never falls back to `last`.

## Standalone YOYO prediction

To run inference on a model without a linked BenchRep training run, supply its class or instance through [`PredictionOverrides`][benchrep.PredictionOverrides] and provide either a dataset configuration or a datamodule override. The weights can already be loaded into the supplied instance, be loaded by the supplied class during construction, or come from an absolute `.ckpt` path specified in `source.checkpoint`. See [Select a checkpoint](#select-a-checkpoint) for weight-selection rules.

See [Bring your own model or datamodule](../../guides/bring-your-own-model-or-datamodule.md#predict-with-a-pretrained-model) for a pretrained example, and [export selection](exports.md#yoyo-output-selection) for the required output configuration.

## Supply runtime implementations

Training with an external model requires a compatible model override for prediction. BenchRep cannot recreate its Python implementation from a class name recorded in YAML. Supply its class or instance; constructor parameters belong under the config's `overrides.model.params`. Omitted parameters can inherit from training, but an already constructed instance requires an empty parameter mapping. See [Classes and instances](../extensibility/runtime-implementations.md#classes-and-instances).

<strong class="highlight">Selecting a checkpoint replaces the supplied instance’s weights too.</strong> Its state structure must be compatible with that checkpoint. Canonical and YOYO families accept whole-model overrides; all 4 families accept datamodule overrides. Their [runtime contracts](../extensibility/runtime-implementations.md#compatibility-checks-and-runtime-checks) differ.

An external training datamodule does not necessarily require an external prediction datamodule: explicit prediction dataset settings can provide a config-built data path instead. A prediction datamodule override bypasses dataset construction, transforms, and ordinary loader settings, while inference/export settings and `data.max_batches` still apply. See [Overrides](../workflows/overrides.md#supply-an-implementation).

## Choose inference data and behavior

With a linked manifest, prediction inherits applicable settings that have not been replaced. Dataset and preprocessing inheritance requires config-built training data; an external datamodule's internal behavior cannot be recovered from the manifest.

| Setting | Prediction behavior |
| --- | --- |
| Dataset | An explicit prediction dataset replaces the training selection; otherwise the config can be inherited |
| Transforms | Omitted/null inherits training's validation-applicable processing; `[]` disables it; an explicit list replaces it |
| Loader settings | Batch size and worker count can be overridden; prediction disables validation splitting and incomplete-batch dropping |
| Reproducibility | Seed, worker seeding, determinism, and matrix-multiplication precision inherit unless explicitly set |
| Trainer | General training Trainer settings are reused, with prediction logging/checkpointing disabled and training callbacks omitted |

Inheriting a dataset config does not recover the exact validation subset. Prediction constructs a dataset independently and reads its selected split. See [Prediction data](../data/datamodules.md#prediction-data) and [Transform inheritance](../data/transforms.md#prediction-inherits-validation-processing).

Internally built VAEs decode the posterior mean by default during prediction; `inference.canonical_vae_reconstruction_latent_source: sample` selects sampled latents instead. Composite models can [reroute selected assembly inputs](../workflows/overrides.md#adjust-composite-wiring-for-prediction), such as a decoder's input from a latent sample to its mean. These are family-specific controls, described in [Canonical models](../models/canonical.md) and [Composite models](../models/composite.md).

## Implementation: reconstruct, load, predict

`resolve_prediction_config()` combines the source manifest, when present, with prediction settings into a `PredictionRunSpec`. It resolves the checkpoint, data and inference settings, Composite specifications when applicable, and export plan. It also records which values were inherited and writes their effective values into the resolved config. See the [prediction resolver](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/assembly/resolvers/prediction_config_resolver.py).

The workflow then:

1. Constructs the data path and calls `build_model()`, or uses `build_runtime_component()` for supplied classes and instances.
2. Calls `validate_predict_contract_compatibility()`. If a checkpoint is selected, `prepare_predict_source_inputs()` loads and validates it before `model.load_state_dict()` restores its state.
3. Sets the model to evaluation mode and builds a prediction Trainer.
4. Calls `Trainer.predict(..., return_predictions=True)`, which invokes the model's `predict_step()` for each batch.
5. Calls `validate_prediction_outputs()`, then passes valid results to the [exporter](exports.md#implementation-from-prediction-batches-to-artifacts).

Checkpoint loading restores model state without resuming optimizer progress. Prediction uses `predict_step()` and its output contract, which can differ from calling `forward()` directly. See the shared `_predict()` workflow in [predict.py](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/workflows/predict.py).

!!! warning "Export selection does not limit inference"
    The workflow collects prediction batches before exporting. Selecting fewer exported keys or reconstruction examples does not skip forward branches or reduce how many batches are inferred. Use `data.max_batches` for a diagnostic limit, and account for the memory needed to retain predictions.
