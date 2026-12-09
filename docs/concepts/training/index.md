# Training

This section covers training-specific behavior, building on the shared infrastructure described in [Workflow implementation](../workflows/workflow-anatomy.md).

The training workflow brings the model and datamodule into Lightning's training loop. BenchRep constructs or accepts these objects, configures the Trainer and callbacks, and records the run and its checkpoints. The model owns the batch computation and objective; the workflow coordinates execution around it.

Use [`train_ae()`][benchrep.train_ae], [`train_vae()`][benchrep.train_vae], [`train_composite()`][benchrep.train_composite], or [`train_yoyo()`][benchrep.train_yoyo] for the corresponding [model family](../models/index.md). Each accepts a training config and workflow overrides; YOYO requires a model override. Training also accepts callback instances through `runtime_callbacks`.

The main controls are separated by responsibility:

| Control | Configuration |
| --- | --- |
| Objective and relative loss contributions | `losses` |
| Parameter updates and learning-rate scheduling | `optimizer` |
| Epochs, devices, precision, and loop behavior | `trainer` |
| Checkpoint selection and stopping criteria | `checkpointing`, `early_stopping` |
| Experiment tracking and diagnostics | `logger`, `inspection`, `additional_callbacks` |

With a whole-model override, including YOYO, the model implements its own objective and optimizer; the `losses` and `optimizer` sections above are bypassed. See [runtime contracts](../extensibility/runtime-implementations.md).

The returned result exposes the model, datamodule, and run records. **The in-memory model retains its weights from the end of fitting; training does not restore the best checkpoint.** To predict from a saved checkpoint, pass the run's manifest path and any required model override to the [prediction workflow](../prediction/loading-models.md).

- **[Training and optimization](optimization.md):** optimizer construction, learning-rate scheduling, Trainer settings, and the execution loop.
- **[Callbacks and checkpoints](callbacks.md):** callback sources, checkpoint policies, early stopping, and interruption handling.
- **[Monitoring and inspection](inspection.md):** logs, experiment tracking, gradient measurements, and architecture graphs.

Model-specific computations and loss aggregation are explained under [Models & objectives](../models/index.md).