# Statuses and failures

Status reports describe workflow completion and recorded issues. They appear in the manifest and, when the workflow returns, in the result object's `status_report`. Prediction and evaluation also retain outcomes for individual operations.

## Read the outcome, not just the file list

| Status | Meaning |
| --- | --- |
| `completed` | Completed without recorded issues |
| `completed_with_warnings` | Completed with issues to inspect |
| `partially_completed` | An aggregate contains both successful and incomplete work |
| `failed` | An operation failed, or workflow completion requirements were not met |
| `disabled` | The operation was not enabled and is excluded from aggregation |
| `skipped` | The operation did not run, for example because a prerequisite failed |
| `completed_after_interruption` | Training finalized after a handled interruption, without recorded errors |

Not every workflow uses every status. Evaluation steps also use temporary `pending` and `running` states, which must be finalized before aggregation.

The accompanying issues explain what happened. Analysis and export outcomes are recorded separately, so an export failure does not necessarily mean its underlying computation failed.

## Training

[`TrainingStatusReport`][benchrep.runtime.status.training.TrainingStatusReport] records the overall status, issues, and any handled interruption signal.

Ordinary training exceptions propagate. If post-training validation marks the run as `failed`, BenchRep writes its failure manifest and raises `RuntimeError` instead of returning a result.

Handled SIGINT or SIGTERM can produce `completed_after_interruption`; this records successful finalization after an early stop, not completion of the requested training duration. See [Interruptions and checkpoint validation](../training/callbacks.md#interruptions-and-checkpoint-validation).

## Prediction

[`PredictionStatusReport`][benchrep.runtime.status.prediction.PredictionStatusReport] separates inference, AnnData export, and reconstruction export. Individual reconstruction pairs also retain their export outcomes.

Exports can succeed independently. **Prediction writes its manifest and then raises `RuntimeError` for either `failed` or `partially_completed` status.** Successful artifacts may therefore exist even though no result object was returned; the exception identifies the manifest to inspect.

See [Prediction export execution](../prediction/exports.md#implementation-from-prediction-batches-to-artifacts) for output validation, family-specific checks, and recovery between export branches.

## Evaluation

[`EvaluationStatusReport`][benchrep.runtime.status.evaluation.EvaluationStatusReport] groups operation outcomes under `anndata`, `reconstructions`, and `exports`, alongside the overall status.

Recoverable analysis failures allow independent steps to continue; unsuccessful prerequisites cause dependent steps to be skipped. Unexpected analysis exceptions propagate. See [Pipeline failure handling](../evaluation/inputs.md#execute-steps-and-track-outcomes) and [Export outcomes](../evaluation/figures.md#implementation-and-export-outcomes) for their separate recovery rules.

**Evaluation can return a result with `partially_completed` or `failed` status when it reaches finalization.** Inspect the affected operations and their issues when expected metrics or artifacts are missing.

## How statuses are built

`build_training_status_report()`, `build_prediction_status_report()`, and `build_evaluation_status_report()` assemble the reports from recorded issues and outcomes. Training gives errors precedence over interruptions, then warnings. Prediction aggregates inference and enabled exports; evaluation aggregates operations into section statuses before determining the workflow status. See the [status implementations](https://github.com/uhlmanngroup/BenchRep/tree/main/src/benchrep/runtime/status).

Finalization writes the report into the manifest and logs an outcome summary. Earlier configuration, loading, construction, or execution failures can raise before a final manifest exists.

See the [status reference](../../reference/results.md#status-reports) for report fields and [Workflow implementation](../workflows/workflow-anatomy.md#viii-finalize-records-and-return) for finalization.