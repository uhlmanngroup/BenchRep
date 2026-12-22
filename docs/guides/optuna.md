# Tune with Optuna

<strong class="highlight">How can I tune training hyperparameters for better digit clustering?</strong> This example uses [Optuna](https://optuna.readthedocs.io/en/stable/) to tune a composite variational autoencoder (VAE) on [MNIST](../concepts/data/datasets.md#toy-datasets). Each "trial" trains one configuration. Trials that finish training export validation embeddings and receive a clustering score. During training, Optuna can stop a trial early based on its validation reconstruction error.

[:material-script-text-outline: View script](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/examples/usage/10_optuna_composite_vae.py){ .md-button }
[:material-file-cog-outline: View configs](https://github.com/uhlmanngroup/BenchRep/tree/main/src/benchrep/examples/configs/10_optuna_composite_vae){ .md-button }
{: .br-tutorial-resources }

## Run the example

The `optuna` extra installs Optuna, its Lightning pruning callback, and its dashboard. From the directory where you want to keep the data and outputs, run:

```bash
python -m pip install "benchrep[optuna] @ git+https://github.com/uhlmanngroup/BenchRep.git"
python -m benchrep.examples.usage.10_optuna_composite_vae
```

The first run downloads MNIST to `data/mnist/`. Allow some time for the study: the script attempts 10 trials in sequence, each with up to 10 training epochs. Trials that finish training also run prediction and evaluation. The script writes results to `outputs/optuna_composite_vae/<timestamp>/`. Open <http://127.0.0.1:8080> to follow progress while the study runs.

!!! note "Trial 0 fails deliberately"
    To demonstrate error handling, the example sets `num_workers: 0` and `persistent_workers: true` for trial 0. This triggers a validation error before training starts:

    ```text
    1 validation error for TrainingConfig
    datamodule
      Value error, `datamodule.persistent_workers=True` requires `datamodule.num_workers` to be greater than zero.
    ```

    The script catches and records the error, and Optuna continues with trial 1.

## Configure the study

An Optuna **study** runs a sequence of **trials**. The sampler suggests hyperparameters, the pruner decides whether to stop training early, and the objective returns a score for each completed trial. The script keeps the study history in `optuna.db` so the dashboard can read it during and after the run.

```python
storage = f"sqlite:///{(OUTPUT_DIR / 'optuna.db').resolve()}"
study = optuna.create_study(
    direction="minimize",
    sampler=optuna.samplers.TPESampler(seed=SEED),
    pruner=optuna.pruners.MedianPruner(
        n_startup_trials=5,
        n_warmup_steps=5,
    ),
    storage=storage,
)
```

The pruner sees validation reconstruction MSE during training and treats lower values as better. The objective returns negative adjusted mutual information (AMI) after evaluation. Minimizing that value ranks completed trials by highest AMI.

The pruner first needs at least 5 completed trials to build a reference and gives each trial a 5-epoch warmup. It compares the current trial’s best validation MSE so far with the median validation MSE reported by previously completed trials at the same epoch. See the [median pruner reference](https://optuna.readthedocs.io/en/stable/reference/generated/optuna.pruners.MedianPruner.html).

!!! tip "Let the sampler use previous trial results"
    The TPE sampler starts with random suggestions and uses previous trial results to guide later suggestions. Its default 10 startup trials keep this example in the random phase. For an adaptive search, increase `N_TRIALS` or lower the sampler's `n_startup_trials`. The sampler and pruner have separate startup settings. See the [TPE reference](https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.TPESampler.html).

## Follow one trial

The following excerpts follow `run_trial()` from the sampler's suggestions through training, prediction, and evaluation. See [Run your first workflow chain](first-workflow-chain.md#how-the-workflows-connect) for the basic manifest handoffs.

### Sample and apply hyperparameters

The composite VAE uses an [MLP encoder][benchrep.architecture.encoders.mlp.MLPEncoder], a [Gaussian variational head][benchrep.architecture.heads.variational.GaussianVariationalHead], and an [MLP decoder][benchrep.architecture.decoders.mlp.MLPDecoder]. Each trial samples four settings:

| Hyperparameter | Search space | What changes |
| --- | --- | --- |
| Learning rate | `1e-5` to `1e-2`, logarithmic | Adam learning rate |
| Beta | `1e-4` to `1.0`, logarithmic | Weight of the KL divergence term |
| Latent dimension | `8`, `16`, `32`, `64` | Variational head's latent dimension and decoder input dimension |
| Hidden width | `64`, `128`, `256` | Encoder and decoder hidden-layer widths |

```python
learning_rate = trial.suggest_float("learning_rate", 1e-5, 1e-2, log=True)
beta = trial.suggest_float("beta", 1e-4, 1.0, log=True)
latent_dim = trial.suggest_categorical("latent_dim", [8, 16, 32, 64])
hidden_width = trial.suggest_categorical("hidden_width", [64, 128, 256])
```

[`update_config()`][benchrep.update_config] returns a new training config with the sampled values applied and the resulting config validated. The head's latent dimension and the decoder's input dimension change together. Setting `run.output_root` gives the trial its own directory. Both flags in `TrainingConfigContext` are false because BenchRep builds the model and datamodule from config. See [Python config objects](configure-workflows/index.md#python-config-objects).

```python
from benchrep import TrainingConfigContext, update_config

CONFIG_CONTEXT = TrainingConfigContext(external_model=False, external_datamodule=False)
components = "composite_model_components"

config = update_config(
    BASE_CONFIG,
    {
        "run.output_root": OUTPUT_DIR / f"trial_{trial.number:04d}",
        "optimizer.params.lr": learning_rate,
        "losses.regularization.0.weight": beta,
        f"{components}.image_encoder.params.hidden_dims": [hidden_width],
        f"{components}.image_decoder.params.hidden_dims": [hidden_width],
        f"{components}.variational_head.params.latent_dim": latent_dim,
        f"{components}.image_decoder.params.input_dim": latent_dim,
    },
    context=CONFIG_CONTEXT,
)
```

### Train and prune

Pass the pruning callback through `runtime_callbacks`. The callback is created in Python because it needs the current `trial`.

```python
training_result = train_composite(
    config=config,
    runtime_callbacks=[
        PyTorchLightningPruningCallback(
            trial, monitor="losses/val/reconstruction/mse"
        ),
    ],
)
```

After each validation epoch during training, the callback reports reconstruction MSE and raises `TrialPruned` if the pruner stops the trial. This ends the trial before prediction and evaluation. For trials that finish training, the training YAML also selects the best checkpoint by validation reconstruction MSE. This keeps checkpoint selection on the same metric as beta changes the weight of the KL term. See [Callbacks and checkpoints](../concepts/training/callbacks.md) and the [Lightning pruning callback reference](https://optuna-integration.readthedocs.io/en/stable/reference/generated/optuna_integration.PyTorchLightningPruningCallback.html).

### Score the validation embeddings

The prediction YAML selects the best checkpoint and exports its latent means (`z_mu`) to AnnData. To score the trial on the same validation subset used during training, pass `training_result.datamodule.val_dataset` as the prediction dataset. The runtime datamodule retains that subset and its transforms. See [External models and datamodules](../concepts/extensibility/runtime-implementations.md) for the runtime override contract. The training manifest identifies the checkpoint, and the prediction manifest supplies the exported AnnData to evaluation.

```python
validation_dataset = training_result.datamodule.val_dataset

prediction_result = predict_composite(
    config=example_config_path(EXAMPLE, stage="prediction"),
    overrides=PredictionOverrides(
        training_manifest_path=training_result.manifest_path,
        datamodule=BenchRepDataModule(
            predict_dataset=validation_dataset,
            val_fraction=0.0,
            batch_size=128,
            num_workers=0,
            seed=SEED,
        ),
    ),
)

evaluation_result = evaluate(
    config=example_config_path(EXAMPLE, stage="evaluation"),
    overrides=EvaluationOverrides(
        prediction_manifest_path=prediction_result.manifest_path,
    ),
)
```

Evaluation runs k-means with 10 clusters, with AMI measuring how closely the clustering agrees with the ground truth. Use the keys from `metrics.json` to retrieve the score:

```python
ami = float(evaluation_result.get_metric(
    "clustering", "external", "kmeans", "metrics", "adjusted_mutual_info", "value"
))
if not math.isfinite(ami):
    raise ValueError(f"Evaluation returned non-finite AMI: {ami}")

return -ami
```

With this setup, pruning saves time by stopping trials with poor reconstruction, though some of those trials might have produced useful clusters.

## Run and record trials

You can pass `run_trial()` directly to `study.optimize()`. This example wraps it in `objective()` to record exceptions for `trials.csv` outside the workflow code. The wrapper saves the intended output directory before calling `run_trial()` and records the exception type and message as trial attributes if it fails.

Trial 0 deliberately triggers a `pydantic.ValidationError`. The wrapper re-raises the error so Optuna marks the trial as failed. `catch=(ValidationError,)` would suffice for this case. The example uses `catch=(Exception,)` so the study continues after other trial errors too. The wrapper passes `TrialPruned` through separately so Optuna records the trial as pruned.

```python
study.optimize(
    objective,
    n_trials=N_TRIALS,
    gc_after_trial=True,
    catch=(Exception,),
    callbacks=[save_trials_csv],
    n_jobs=1,
)
```

The CSV callback updates `trials.csv` after each trial, and the script writes it again on exit. When adapting the example, remove the deliberate failure and narrow `catch` to the exceptions you expect.

??? warning "Parallel trials"
    Keep `n_jobs=1` in each process. Optuna uses threads for higher values, and **concurrent BenchRep workflows require separate processes**. Have each worker load the same named study from shared storage, such as `JournalStorage` on one machine or PostgreSQL across machines. Use a common output root with a distinct directory per trial, assign CPUs or GPUs to each worker, and divide the trial budget among workers. Keep the dashboard and CSV export in one process. See Optuna's [parallel optimization guide](https://optuna.readthedocs.io/en/stable/tutorial/10_key_features/004_distributed.html) and PyTorch's [multiprocessing guidance](https://docs.pytorch.org/docs/stable/notes/multiprocessing.html) for GPU process startup.

## Inspect the outputs

Open `outputs/optuna_composite_vae/<timestamp>/`. A completed trial has a separate run directory for each BenchRep workflow.

```text
<timestamp>/
├── optuna.db
├── trials.csv
└── trial_0001/             # Representative completed trial
    ├── training/<run_id>/
    ├── prediction/<run_id>/
    └── evaluation/<run_id>/
```

`optuna.db` stores the study history, including per-epoch MSE for the dashboard. `trials.csv` lists trial states, sampled parameters, timings, output directories, and captured errors. Filter to `COMPLETE` trials when comparing the `value` column. Those values are negative AMI. A pruned trial can have its last reported MSE in that column, and a failed trial may have no output directory. The script prints the best completed trial's AMI with its original sign.

To inspect the saved study after the live dashboard stops, pass its SQLite database to the [Optuna Dashboard CLI](https://optuna-dashboard.readthedocs.io/en/latest/getting-started.html):

```bash
optuna-dashboard "sqlite:///outputs/optuna_composite_vae/<timestamp>/optuna.db"
```

To trace a trial's score back to its embeddings, config, and checkpoint, start with its evaluation manifest. See [Trace an evaluation result](trace-an-evaluation-result.md).
