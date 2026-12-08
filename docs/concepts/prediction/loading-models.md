# Loading models for prediction

Prediction needs a model implementation and the weights to use. Config-built canonical and Composite models are reconstructed from a training manifest and load a selected checkpoint. External canonical models still require that manifest and checkpoint, but you supply the implementation. YOYO always requires a model override and can either load a checkpoint or retain the supplied model's current weights.

## Select the training run

The prediction entrypoint must match the family recorded by training. For example:

```python
from benchrep import PredictionOverrides, predict_vae

prediction_result = predict_vae(
    config="prediction.yaml",
    overrides=PredictionOverrides(
        training_manifest_path=training_result.manifest_path,
    ),
)
```

The manifest path override takes precedence over the config's source path. The resolver reads the resolved training configuration embedded in `appendix.resolved_config`; the separately saved training YAML is retained as a record, rather than reread as the source of construction settings.

For config-built models, the recorded architecture and losses are reconstructed so the new model has the structure needed to load its checkpoint. Loss modules may themselves have parameters, even though prediction does not evaluate the losses. External component registrations must therefore be available in the prediction process as well. See [Registries and discovery](../extensibility/discovery.md).

## Select a checkpoint

```yaml
source:
  training_manifest_path: outputs/training/my-run/records/metadata/training_manifest.yaml
  checkpoint: best
```

The path above is illustrative; use the actual manifest path returned or printed by training.

| `checkpoint` | Selection |
| --- | --- |
| `best` | The best checkpoint recorded in the training manifest |
| `last` | The recorded last checkpoint |
| A bare filename ending in `.ckpt` | That file within the training run's checkpoint directory |
| An absolute `.ckpt` path | That explicit checkpoint file |

The selected file must exist. Canonical and Composite prediction default to `best` and require a linked manifest, even with an absolute checkpoint path.

For YOYO, an **omitted** checkpoint selects the recorded best checkpoint if present, otherwise last, when a manifest is linked. Without a manifest, omission uses current model weights. Explicit `best` never falls back to last, and a recorded best path pointing to a missing file is an error.

## Standalone YOYO prediction

Supply a model class or instance through [`PredictionOverrides`][benchrep.PredictionOverrides], with either an explicit dataset configuration or a datamodule override. No training manifest is needed. An instance can already hold pretrained weights; a class must initialize the desired model through its constructor and configured parameters.

- Omit `source.checkpoint`, or set it to `null`, to use current weights without a manifest.
- Set an absolute `.ckpt` path to load a checkpoint containing a compatible `state_dict`.
- With a linked YOYO manifest, explicit `checkpoint: null` still retains current weights; the manifest can supply inherited settings without supplying weights.

Relative checkpoint selections need a linked run. A linked manifest must belong to the YOYO family. See [Bring your own model or datamodule](../../guides/bring-your-own-model-or-datamodule.md#predict-with-a-pretrained-model) for a pretrained example, and [export selection](exports.md#yoyo-output-selection) for the required output configuration.

## Supply runtime implementations

Training with an external model requires a compatible model override for prediction. BenchRep cannot recreate its Python implementation from a class name recorded in YAML. Supply its class or instance; constructor parameters belong under the config's `overrides.model.params`. Omitted parameters can inherit from training, but an already constructed instance requires an empty parameter mapping. See [Classes and instances](../extensibility/runtime-implementations.md#classes-and-instances).

<strong class="highlight">Selecting a checkpoint replaces the supplied instance’s weights too.</strong> Its state structure must be compatible with that checkpoint. Canonical and YOYO families accept whole-model overrides; all four families accept datamodule overrides. Their [runtime contracts](../extensibility/runtime-implementations.md#compatibility-checks-and-runtime-checks) differ.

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
