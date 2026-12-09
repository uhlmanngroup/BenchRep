# Evaluation

This section covers evaluation-specific behavior, building on the shared infrastructure described in [Workflow implementation](../workflows/workflow-anatomy.md).

Evaluation asks what a representation preserves, how observations organize within it, and how well reconstructed images match their inputs. It operates on saved artifacts, so you can compare outputs from BenchRep models and external tools through the same workflow.

The [`evaluate()`][benchrep.evaluate] entrypoint accepts an evaluation config and optionally a prediction manifest through [`EvaluationOverrides`][benchrep.EvaluationOverrides]. It does not load a model or run inference. Its two input branches can run independently or together:

| Input | Analyses | Main outputs |
| --- | --- | --- |
| AnnData file containing a sample-by-feature matrix | Dimensionality reduction, clustering, embedding and clustering metrics, supervised predictability probes | Evaluated AnnData, metrics, diagnostic figures |
| Bundle of input images and their reconstructions | Reconstruction metrics and pixelwise errors | Metrics, comparison grids, optional TIFFs |

The evaluation config selects analyses and their parameters. The workflow resolves and validates the artifacts, runs the selected steps, and exports results into a new run directory. Its returned [`EvaluationWorkflowResult`][benchrep.workflows.evaluate.EvaluationWorkflowResult] exposes the results and their status, including successful analyses retained after a recoverable failure elsewhere.

Clustering agreement, linear predictability, and reconstruction accuracy assess different properties. Choose analyses that match your comparison, keeping observations, preprocessing, and evaluation settings comparable across runs.

- **[Inputs and evaluation pipelines](inputs.md):** artifact selection, automatic step activation, execution order, and recovery from failures.
- **[Reductions and clustering](reductions-clustering.md):** which representation each method uses and where it stores its results.
- **[Metrics and their contracts](metrics.md):** metric selection, inputs, result formats, and retrieving scores.
- **[Predictability probes](predictability.md):** learning supervised probes on embeddings, cross-validation, and nested hyperparameter tuning.
- **[Reconstruction evaluation](reconstructions.md):** aligned image comparisons, channel reductions, and error maps.
- **[Figures and visualization](figures.md):** projections, annotation-based coloring, reconstruction grids, and export behavior.

Field-level defaults are listed in the [evaluation schema reference](../../reference/schemas/evaluation.md). For the upstream choice of which representations and images to save, see [Selecting prediction exports](../prediction/exports.md).
