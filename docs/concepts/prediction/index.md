# Prediction

This section covers prediction-specific behavior, building on the shared infrastructure described in [Workflow implementation](../workflows/workflow-anatomy.md).

Prediction applies a trained model to a dataset and exports representations, reconstructions, or both. It is a separate run, with its own configuration, directory, status report, and manifest, linked to a training run when one is supplied. YOYO can also predict from an externally supplied model without prior BenchRep training.

Use [`predict_ae()`][benchrep.predict_ae], [`predict_vae()`][benchrep.predict_vae], [`predict_composite()`][benchrep.predict_composite], or [`predict_yoyo()`][benchrep.predict_yoyo] to match the model family. Supply the training manifest through `source.training_manifest_path` or [`PredictionOverrides`][benchrep.PredictionOverrides], unless using [standalone YOYO prediction](loading-models.md#standalone-yoyo-prediction).

The manifest supplies recorded settings and checkpoint locations. The prediction config selects the data, inference behavior, and outputs:

| Decision | Configuration |
| --- | --- |
| Training run and checkpoint | `source` |
| Prediction samples and processing | `dataset`, `transform_pipelines`, `data` |
| Randomness and model-specific inference behavior | `inference` |
| Representations, annotations, and reconstruction examples to save | `exports` |

Prediction does not optimize the model or calculate its training objective. Its exports become inputs to [evaluation](../evaluation/index.md), which measures their properties independently.

- **[Loading models for prediction](loading-models.md):** checkpoint selection, inherited settings, runtime implementations, and the execution mechanism.
- **[Selecting prediction exports](exports.md):** AnnData contents, reconstruction bundles, sample selection, and export handling.

See [Run directories and result objects](../results/runs.md) for the returned predictions and artifact paths, and [Statuses and failures](../results/statuses.md) for failure behavior.
