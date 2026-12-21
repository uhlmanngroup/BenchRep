<h1>
  <img src="docs/assets/logo-wordmark-light.svg#gh-light-mode-only"
       alt="BenchRep" width="340">
  <img src="docs/assets/logo-wordmark-dark.svg#gh-dark-mode-only"
       alt="BenchRep" width="340">
</h1>

[![CI](https://github.com/uhlmanngroup/BenchRep/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/uhlmanngroup/BenchRep/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/uhlmanngroup/BenchRep/branch/main/graph/badge.svg)](https://app.codecov.io/gh/uhlmanngroup/BenchRep)
[![Python versions](https://img.shields.io/badge/Python-3.12%E2%80%933.14-3776AB?logo=python&logoColor=white)](https://github.com/uhlmanngroup/BenchRep/blob/main/.github/workflows/ci.yml)
[![Operating systems](https://img.shields.io/badge/OS-Ubuntu%20%7C%20macOS%20%7C%20Win-F3BA02)](https://github.com/uhlmanngroup/BenchRep/blob/main/.github/workflows/ci.yml)
[![Docs](https://github.com/uhlmanngroup/BenchRep/actions/workflows/docs.yml/badge.svg?branch=main)](https://uhlmanngroup.github.io/BenchRep/)

Built on PyTorch Lightning, **BenchRep** is an extensible, configuration-driven Python workbench for developing and benchmarking representation learning models in microscopy and beyond.

> [!NOTE]
> BenchRep is an early, pre-1.0 research project under active development. APIs, schemas, contracts, and supported components may still change.

## Why BenchRep?

**Benchmarking.** Compare representations from different models using shared evaluation settings, including outputs produced outside BenchRep. Export metrics and figures with records that trace results back to their inputs and configuration.

**Experimentation.** Swap components and objectives, assemble multi-input or multitask architectures, or bring your own model implementation. Use pretrained weights, inspect training behavior, and automate hyperparameter tuning with Optuna.

**Education.** Explore representation learning with less coding overhead. Configure experiments through YAML, Python, or browser wizards, and inspect model structure through architecture diagrams.

## How it works

### Workflows

**Training** fits a model and saves checkpoints. **Prediction** exports representations and reconstructions. **Evaluation** measures reconstruction quality, clustering, predictability, and batch effects, producing metrics, figures, and AnnData-integrated outputs.

Connect workflows by passing their manifest paths, or evaluate external embeddings and reconstructions directly. Each workflow returns a Python result object and records its configuration, runtime environment, and status, including warnings and failures.

![BenchRep workflow chain](docs/assets/workflow-chain-light.svg#gh-light-mode-only)
![BenchRep workflow chain](docs/assets/workflow-chain-dark.svg#gh-dark-mode-only)

<sub>*Dash-dot arrows mark optional connections. Wands mark configuration wizards. Prediction can skip the training manifest for certain supplied models.*</sub>

### Model families

A **model family** defines how models are constructed or supplied and the interfaces they follow. Choosing a different encoder, for example, changes the model without changing its family.

- **Canonical families — Autoencoder and VAE:** predefined component connections and model behavior, with configurable encoders, decoders, and objectives.
- **Non-canonical families — Composite and YOYO:** Composite builds models from selected components and explicitly declared connections and objectives. YOYO ("You're On Your Own") accepts a supplied LightningModule implementation for maximum modeling flexibility.

![BenchRep model families](docs/assets/model-families-vconcise-light.svg#gh-light-mode-only)
![BenchRep model families](docs/assets/model-families-vconcise-dark.svg#gh-dark-mode-only)

Think of the families as different ways to lay the tracks: **canonical families** provide a predefined route with configurable parts; **Composite** lets you lay the tracks and checks their connections; **YOYO** leaves you to drive off-road, with control and responsibility for your model's behavior.

All four families support training with pretrained weights. YOYO also supports prediction from supplied weights without a prior BenchRep training run.

### Datasets and components

Registries let you select built-in or externally registered components by name, including datasets, transforms, encoders, decoders, heads, and losses.

[Built-in datasets](https://uhlmanngroup.github.io/BenchRep/dev/concepts/data/datasets/#built-in-datasets) range from classic toy datasets such as MNIST to microscopy datasets from the Broad Bioimage Benchmark Collection (BBBC) and OpenCell. You can also [register your own dataset](https://uhlmanngroup.github.io/BenchRep/dev/guides/register-components/#adapt-an-external-dataset).

## Installation

BenchRep requires Python 3.12 or newer. Install directly from GitHub using Git.

```bash
python -m pip install "benchrep @ git+https://github.com/uhlmanngroup/BenchRep.git"
```

> [!WARNING]
> On macOS, [XGBoost evaluation can hang](https://uhlmanngroup.github.io/BenchRep/dev/known-issues/#xgboost-on-macos). Both `full` and `dev` include XGBoost. For the [quick start](#quick-start), the `scverse` extra is enough.

The `full` extra adds browser wizards, Optuna, UMAP, t-SNE, external loggers, model graphs, XGBoost probes, and example data preparation tools.

```bash
python -m pip install "benchrep[full] @ git+https://github.com/uhlmanngroup/BenchRep.git"
```

For Leiden clustering, install the [`benchrep-leiden`](https://github.com/uhlmanngroup/benchrep-leiden) plugin separately in the same environment, even if you have already installed BenchRep with the `full` or `dev` extra.

```bash
python -m pip install "benchrep-leiden @ git+https://github.com/uhlmanngroup/benchrep-leiden.git@main"
```

Architecture diagrams additionally need the [Graphviz system executable](https://graphviz.org/download/). For individual extras and editable installations, see the [installation guide](https://uhlmanngroup.github.io/BenchRep/dev/guides/installation/).

## Quick start

Train a variational autoencoder (VAE) on MNIST and see how well its embeddings separate handwritten digits. The [first tutorial](https://uhlmanngroup.github.io/BenchRep/dev/guides/first-workflow-chain/) walks through the resulting clusters, UMAP plots, and reconstructions.

The example uses the `scverse` extra for UMAP. Skip this installation step if you already installed `full` or `dev`.

```bash
python -m pip install "benchrep[scverse] @ git+https://github.com/uhlmanngroup/BenchRep.git"
```

Run the packaged example from the directory where you want to keep downloaded data and outputs.

```bash
python -m benchrep.examples.usage.01_yaml_pipeline
```

To run the same workflows from a Python script, use the packaged configurations and pass each manifest path to the next workflow.

```python
from benchrep import (
    train_vae,
    predict_vae,
    evaluate,
    PredictionOverrides,
    EvaluationOverrides,
)
from benchrep.examples import example_config_path


def main():
    example = "01_yaml_pipeline"

    training_result = train_vae(
        config=example_config_path(example, stage="training"),
    )

    prediction_result = predict_vae(
        config=example_config_path(example, stage="prediction"),
        overrides=PredictionOverrides(
            training_manifest_path=training_result.manifest_path,
        ),
    )

    evaluation_result = evaluate(
        config=example_config_path(example, stage="evaluation"),
        overrides=EvaluationOverrides(
            prediction_manifest_path=prediction_result.manifest_path,
        ),
    )
    print(f"Evaluation outputs: {evaluation_result.run_context.output_dir}")


if __name__ == "__main__":
    main()
```

Each result exposes its `manifest_path` and `run_context.output_dir`. To change the experiment, copy the [example YAMLs](src/benchrep/examples/configs/01_yaml_pipeline/) into your working directory, edit them, and pass their paths as `config`.

## Configuration wizards

Create or edit workflow configurations in your browser, with field documentation, component discovery, validation, and YAML export. With the `gui` extra installed (also included in `full`), launch a wizard using a packaged configuration:

```python
from benchrep import configure_workflow
from benchrep.examples import example_config_path
from benchrep.interfaces.model_families import VAE_FAMILY

configured = configure_workflow(
    stage="training",
    model_family=VAE_FAMILY,
    config=example_config_path("01_yaml_pipeline", stage="training"),
)
```

The wizard opens automatically in your browser. Omit `config` to start fresh. Wizards are available for training, prediction, and evaluation; they configure workflows without running them.

![BenchRep training configuration wizard](docs/assets/configuration-wizard-light.png#gh-light-mode-only)
![BenchRep training configuration wizard](docs/assets/configuration-wizard-dark.png#gh-dark-mode-only)

## Documentation and examples

The [documentation website](https://uhlmanngroup.github.io/BenchRep/) includes tutorials, Concepts & design, and the API reference.

- [Usage examples](src/benchrep/examples/usage/): workflow configuration, external components, pretrained encoders, Composite assembly, training monitoring, contrastive learning, and Optuna tuning.
- [Example configurations](src/benchrep/examples/configs/): YAML settings accompanying the scripts and starting points for your own experiments.

Want to report a bug, propose a fix, or extend BenchRep’s built-in functionality? See [Contributing](https://uhlmanngroup.github.io/BenchRep/dev/contributing/).

## Citation and licensing

If you use BenchRep in your research, please cite the software using **Cite this repository** on GitHub or the metadata in [`CITATION.cff`](CITATION.cff). Include the version or Git commit you used.

BenchRep is available under the [BSD-3-Clause license](LICENSE). The optional [`benchrep-leiden` plugin](https://github.com/uhlmanngroup/benchrep-leiden) is distributed separately under [GPL-3.0-or-later](https://github.com/uhlmanngroup/benchrep-leiden/blob/main/LICENSE). The [built-in datasets](https://uhlmanngroup.github.io/BenchRep/dev/concepts/data/datasets/#built-in-datasets) have their own licenses and attribution requirements.
