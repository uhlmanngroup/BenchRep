# Trace an evaluation result

<strong class="highlight">Which data and checkpoint produced this score, and did evaluation finish?</strong> Use the manifest from [Run your first workflow chain](first-workflow-chain.md) to check what completed and trace the clustering AMI to its inputs and settings.

[:material-script-text-outline: View script](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/examples/usage/01_yaml_pipeline.py){ .md-button }
[:material-file-cog-outline: View configs](https://github.com/uhlmanngroup/BenchRep/tree/main/src/benchrep/examples/configs/01_yaml_pipeline){ .md-button }
{: .br-tutorial-resources }

## Open the evaluation manifest

Use the `Evaluation manifest:` path printed by example 01, or find `records/metadata/evaluation_manifest.yaml` inside the evaluation output directory. [Run the example](first-workflow-chain.md#run-the-example) if needed. Substitute your path below and run the snippets in order in one Python session.

```python
import json
from pathlib import Path

import yaml

manifest_path = Path("/absolute/path/to/evaluation_manifest.yaml")
with manifest_path.open(encoding="utf-8") as stream:
    evaluation = yaml.safe_load(stream)

print(evaluation["run"]["run_name"], evaluation["status"])
```

**Example output**

```text
01_yaml_pipeline_vae_20261121-004140 completed
```

## Check and read the clustering score

The top-level `status` summarizes the run. Even a `partially_completed` run can have usable results. Under `status_report`, each active section (`anndata`, `reconstructions`, or `exports`) has its own `status` and `outcomes`.

If AMI is missing from the JSON, check these `status_report` entries in order.

| Outcome | What it tells you |
| --- | --- |
| `anndata.outcomes.kmeans` | Whether k-means assigned clusters |
| `anndata.outcomes.external_clustering_metrics_kmeans` | Whether the comparison with the digit labels ran |
| `exports.outcomes.metrics_json` | Whether the consolidated metrics JSON was written |

Inspect the label comparison outcome.

```python
outcomes = evaluation["status_report"]["anndata"]["outcomes"]
name = "external_clustering_metrics_kmeans"
print(yaml.safe_dump({name: outcomes[name]}, sort_keys=False), end="")
```

**Example output**

```text
external_clustering_metrics_kmeans:
  status: completed
  issues: []
  outputs:
    metrics: adata.uns['benchrep']['metrics']['clustering']['external']['kmeans']
```

`outputs.metrics` locates the clustering metrics inside the evaluated AnnData file listed at `exports.anndata.path`.

If k-means fails, its metric step is skipped. Check `issues` for the reason and `records.run_log_path` for more detail. Check `appendix.resolved_config` if an outcome is absent, since the report omits disabled operations. See [Statuses and failures](../concepts/results/statuses.md).

To read the AMI score, open the metrics JSON at `exports.metrics.path`.

```python
metrics_path = Path(evaluation["exports"]["metrics"]["path"])
with metrics_path.open(encoding="utf-8") as stream:
    metrics = json.load(stream)

kmeans = metrics["clustering"]["external"]["kmeans"]
ami = kmeans["metrics"]["adjusted_mutual_info"]["value"]
print("Clustering AMI:", ami)
```

**Example output**

```text
Clustering AMI: 0.5670049038468766
```

If you have the [`EvaluationWorkflowResult`][benchrep.workflows.evaluate.EvaluationWorkflowResult], pass the same keys in order to [`get_metric()`][benchrep.workflows.evaluate.EvaluationWorkflowResult.get_metric], as in [Run your first workflow chain](first-workflow-chain.md#inspect-the-result).

## Follow the embeddings to the checkpoint

In example 01, both the AnnData file and the reconstruction bundle come from prediction (`source.mode: prediction_manifest`). The evaluation manifest embeds the prediction manifest, which in turn embeds the training manifest.

```python
prediction = evaluation["appendix"]["prediction_manifest"]
training = prediction["appendix"]["training_manifest"]

print("Evaluated embeddings:", evaluation["source"]["anndata"]["path"])
print("Prediction run:", prediction["run"]["run_name"])
print("Primary representation:", prediction["exports"]["anndata"]["primary_key"])
print("Checkpoint used:", prediction["source"]["checkpoint_path"])
print("Training run:", training["run"]["run_name"])
print("Checkpoint monitor:", training["checkpoints"]["monitor"])
```

**Example output**

```text
Evaluated embeddings: /outputs/prediction/01_yaml_pipeline_vae_20261121-004139/anndata/anndata.h5ad
Prediction run: 01_yaml_pipeline_vae_20261121-004139
Primary representation: embedding
Checkpoint used: /outputs/training/01_yaml_pipeline_vae_conv2d_upsample_conv2d_20261121-004118/checkpoints/epoch=004-step=2110.ckpt
Training run: 01_yaml_pipeline_vae_conv2d_upsample_conv2d_20261121-004118
Checkpoint monitor: losses/val/total_weighted_loss
```

K-means reads `adata.X`, which holds the VAE's `embedding`. `Checkpoint used` shows the file that prediction selected for `best`. The training manifest's `checkpoints` section also records the best checkpoint's score and the best and last checkpoint paths.

??? info "When upstream records are absent"
    [Evaluate external outputs](standalone-evaluation.md) uses direct inputs (`source.mode: direct`) without a prediction manifest. In `mixed` mode, check which inputs were supplied directly alongside the prediction manifest. Standalone YOYO prediction can use a supplied model's current weights without a training manifest.

See [Manifests and provenance](../concepts/results/provenance.md).

## Check the model, data, and analysis settings

Each manifest stores the effective settings under `appendix.resolved_config`. The prediction and evaluation manifests list all fields inherited from upstream in one place under `config_inheritance`.

```python
training_config = training["appendix"]["resolved_config"]
prediction_config = prediction["appendix"]["resolved_config"]
evaluation_config = evaluation["appendix"]["resolved_config"]

print("Training model:", training_config["model"])
print("Training split:", training_config["dataset"]["params"]["split"])
print("Prediction split:", prediction_config["dataset"]["params"]["split"])
inherited_fields = prediction["config_inheritance"]["inherited_from_training"]
print("Inherited prediction fields:")
for field in inherited_fields:
    print(f"  {field}")
kmeans_params = evaluation_config["clustering"]["kmeans"]["params"]
print("Requested clusters:", kmeans_params["n_clusters"])
```

**Example output**

```text
Training model: {'name': 'vae', 'params': {'latent_dim': 32}}
Training split: train
Prediction split: test
Inherited prediction fields:
  data.batch_size
  data.num_workers
  exports.reconstructions.seed
  inference.deterministic
  inference.float32_matmul_precision
  inference.seed
  inference.seed_workers
  transform_pipelines
Requested clusters: 10
```

Example 01 fits the VAE on MNIST's `train` split. Prediction runs on the `test` split and [inherits only the training transforms configured to run during validation](../concepts/data/transforms.md#prediction-inherits-validation-processing).

Compare the saved base config (`records.original_config_record_path`, when present) with the resolved YAML (`records.resolved_config_path`) to see changes from overrides, inheritance, and defaults. See [Configuration semantics](../concepts/workflows/configuration.md).

??? note "Configuration alone may not recreate a run"
    Use `construction.config.run_reconstructable_from_resolved_config` to check whether construction requires runtime inputs such as a supplied model, datamodule, or callback. Recreating the run also requires the referenced data, files, and registered implementations.

## Compare the execution environments

If runs with the same settings give different results, compare the environment records for the same workflow stage. For training, use `records.runtime_environment_path` in the training manifest.

```python
environment_path = Path(training["records"]["runtime_environment_path"])
with environment_path.open(encoding="utf-8") as stream:
    environment = yaml.safe_load(stream)

print("BenchRep:", environment["benchrep"]["version"])
print("Python:", environment["platform"]["python"]["version"])
print(yaml.safe_dump(environment["workflow"]["execution"], sort_keys=False))
```

**Example output**

```text
BenchRep: 0.1.0.dev0
Python: 3.12.16
configured:
  accelerator: auto
  devices: auto
  strategy: null
  num_nodes: null
  precision: 32-true
resolved:
  accelerator: CUDAAccelerator
  strategy: SingleDeviceStrategy
  root_device: cuda:0
  device_ids:
  - 0
  num_devices: 1
  num_nodes: 1
  world_size_at_capture: 1
  precision: 32-true
```

| Record | What to compare |
| --- | --- |
| `workflow` | Requested and effective execution settings, seeds, and numerical settings |
| `software` | Package versions and accelerator libraries |
| `hardware`, `platform` | Devices, operating system, and Python runtime |
| `source.git` | BenchRep's source revision and whether it had uncommitted changes, when available |
| `collection_warnings` | Environment details BenchRep couldn't collect |

See [Reproducibility](../concepts/results/reproducibility.md) for what BenchRep records and what you need to preserve.
