# Results & provenance

BenchRep records each run's effective settings, artifacts, and operation outcomes. These records let you inspect results in Python, connect workflows across processes, and trace a score or exported representation back to its source.

Each workflow has its own run directory. Its **result object** exposes live Python objects and output paths; its **manifest** preserves the run record and supplies inputs to downstream workflows. Check the **status report** to establish what succeeded, including when a directory or manifest exists after a failure.

| To answer… | Start with… |
| --- | --- |
| Where did this run write its outputs? | The result's `run_context` and manifest |
| Which settings actually took effect? | `resolved_config.yaml` and manifest inheritance records |
| Which checkpoint or exported data produced this result? | The manifest's source and artifact records |
| What completed, failed, or was skipped? | `status_report` and operation issues |
| Can I reproduce the run elsewhere? | The manifest's reconstructability flag, configurations, upstream artifacts, runtime inputs, and environment record |

- **[Run directories and result objects](runs.md):** output layout, naming, and working with returned objects.
- **[Artifact formats](artifacts.md):** checkpoints, AnnData, reconstruction bundles, metrics, and figures.
- **[Manifests and provenance](provenance.md):** how runs are linked and what configuration can reconstruct.
- **[Reproducibility](reproducibility.md):** seeds, execution settings, and recorded environmental context.
- **[Statuses and failures](statuses.md):** recoverable work, exceptions, and workflow-specific completion rules.
