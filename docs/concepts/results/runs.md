# Run directories and result objects

Each workflow creates a new run directory and, on a normal return, a Python result object. The directory preserves files for later use; the result also gives you access to objects still available in the current process.

## Run identity and layout

[`RunContext`][benchrep.runtime.run_context.RunContext] centralizes paths under:

```text
<output_root>/<stage>/<run_name>/
```

Training and prediction can supply `run.run_name_prefix`; evaluation can supply `run.run_name_stem`. BenchRep combines the resolved name with a timestamp. If that directory already exists, a short UUID suffix avoids overwriting it. Name components are sanitized for filesystem use.

All stages use the same locations for core records, with additional directories for their own outputs:

| Relative location | Contents                                                                                |
| --- |-----------------------------------------------------------------------------------------|
| `records/configs/` | Original configuration, when supplied, and resolved configuration                       |
| `records/logs/` | BenchRep run log and captured console output                                            |
| `records/metadata/` | Stage manifest and runtime-environment record                                           |
| Training: `checkpoints/`, `architecture/` | Lightning checkpoints and available model inspection outputs                            |
| Prediction: `anndata/`, `reconstructions/`, `architecture/` | Exported representations, reconstruction bundles, and available (Composite) model graph |
| Evaluation: `records/metrics/`, `artifacts/`, `figures/` | Metrics, evaluated data, and visualizations                                             |

`RunContext.create()` creates these directories and exposes conventional paths; artifact writers populate them later. An existing directory therefore does not establish that its output was written. Check the export result or manifest for actual files. The naming and layout logic is in [run_context.py](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/runtime/run_context.py).

## Use the returned objects

Every workflow result exposes `config`, `run_spec`, `run_context`, `status_report`, and `manifest_path`. These have distinct purposes:

- **`config`:** the resolved workflow config object used in the run.
- **`run_spec`:** execution instructions object derived during resolution, useful when inspecting how settings were interpreted.
- **`run_context`:** the object storing the run's identity and conventional output paths.
- **`status_report`:** the object storing completion states and recorded issues.
- **`manifest_path`:** the path to the saved manifest used to inspect or connect the run.

The workflow-specific result adds the objects relevant to its work:

| Result | Additional objects |
| --- | --- |
| [`TrainingWorkflowResult`][benchrep.workflows.train.TrainingWorkflowResult] | Model, datamodule, trainer, checkpoint and early-stopping callbacks, and graph paths |
| [`PredictionWorkflowResult`][benchrep.workflows.predict.PredictionWorkflowResult] | Model, datamodule, trainer, per-batch predictions, and export results |
| [`EvaluationWorkflowResult`][benchrep.workflows.evaluate.EvaluationWorkflowResult] | Evaluated AnnData, reconstruction evaluation outputs, and export paths |

For example, after training:

```python
print(training_result.run_context.output_dir)
print(training_result.status_report.status)
print(training_result.checkpoint_callback.best_model_path)
```

Pass `training_result.manifest_path` to prediction to select a saved checkpoint. **The returned training model still holds its final fitting weights**, which may differ from the best checkpoint. See [Loading models for prediction](../prediction/loading-models.md).

## Read a metric without reopening a file

Use `evaluation_result.get_metric()` to read in-memory evaluation metrics; see [Read the results](../evaluation/metrics.md#read-the-results) for examples and lookup behavior.

Result objects expose the current process's objects. Later processes use saved configurations, manifests, and artifacts; see [Manifests and provenance](provenance.md). [Statuses and failures](statuses.md) explains when a workflow raises instead of returning a result.