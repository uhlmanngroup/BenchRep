# Manifests and provenance

A manifest records a workflow's configuration sources, runtime implementations, outcomes, and artifact paths. Manifest paths connect runs across processes: prediction reads training records, and evaluation locates prediction exports.

## Follow the source of a result

Each run writes its manifest under `records/metadata/`:

| Manifest | Records |
| --- | --- |
| `training_manifest.yaml` | Model and data construction, training settings, and checkpoint paths |
| `prediction_manifest.yaml` | Linked training run, selected checkpoint or current YOYO weights, and exported artifacts |
| `evaluation_manifest.yaml` | Sources of the evaluated artifacts, analysis outcomes, and exported results |

Linked upstream manifests are also embedded in the manifest's `appendix` mapping, preserving their recorded provenance. Evaluation distinguishes manifest-linked artifacts from directly supplied files, including runs that combine both sources.

See [Loading models for prediction](../prediction/loading-models.md) and [Evaluation sources](../evaluation/inputs.md#choose-the-source) for source selection. For standalone YOYO prediction with already-loaded weights, BenchRep records the supplied model's class but cannot recover its pretraining history; retain the model identifier, weight version, and preprocessing separately.

## Original, resolved, and embedded configuration

The original configuration preserves the supplied base YAML or config object. The resolved configuration includes applied overrides, inherited values, and resolver-derived settings.

BenchRep saves the resolved configuration before loading evaluation inputs. For example, `metrics.clustering.external.enabled` can still be `null` because automatic activation depends on the reference labels available in `adata.obs`. Check the [evaluation outcomes](statuses.md#evaluation) to see what ran.

The manifest embeds the resolved configuration under `appendix.resolved_config` and links to `records/configs/resolved_config.yaml`. **Prediction reads the embedded training configuration**, not the separate YAML file. Prediction and evaluation list inherited fields under `config_inheritance`.

See [Configuration semantics](../workflows/configuration.md#defaults-and-inherited-settings) for inheritance rules and [Configuration wizards](../workflows/wizards.md#save-and-continue-in-python) for choosing authored or resolved configurations when starting another run.

## What can be reconstructed from configuration?

The manifest field `construction.config.run_reconstructable_from_resolved_config` indicates whether component construction can be repeated without supplying runtime implementations again:

| Workflow | Flag behavior |
| --- | --- |
| Training | `false` when using a model override, datamodule override, or runtime callbacks |
| Prediction | `false` when using a model or datamodule override |
| Evaluation | `true`, because its inputs are artifact paths rather than supplied model or datamodule implementations |

**A `true` value does not guarantee reproducibility.** Registered implementations, dependencies, datasets, and referenced artifacts must still be available. See [Reproducibility](reproducibility.md) for numerical settings and environment records.

Runtime implementation records describe construction sources and class names; they do not serialize the Python objects. See [External models and datamodules](../extensibility/runtime-implementations.md#reconstruct-the-implementation-for-prediction) for what must be supplied again. Runtime callbacks are needed to reproduce their training behavior, but are not required merely to predict from the resulting checkpoint.

## Paths and portability

Workflow-written artifact paths are generally absolute. Relative artifact paths in a manifest resolve against that manifest's directory; paths inside embedded configurations retain the ordinary [configuration path rules](../workflows/configuration.md#how-paths-are-resolved-and-recorded).

Relocating a run therefore requires preserving its linked files and updating affected references. A manifest records provenance and locations; it does not bundle the data, software, or weights.

## How manifests are assembled

During finalization, `write_training_manifest()`, `write_prediction_manifest()`, and `write_evaluation_manifest()` combine resolved settings, runtime descriptions, outcomes, artifact paths, and references to configuration, log, and environment records. They write the resulting mapping as YAML; see the [manifest module](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/records/manifests.py).

A manifest can describe a failed or partially completed run, while an earlier failure can prevent manifest creation. See [Statuses and failures](statuses.md) for interpreting these outcomes.