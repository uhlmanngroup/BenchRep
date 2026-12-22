<img src="https://raw.githubusercontent.com/uhlmanngroup/BenchRep/v1.0.0a1/docs/assets/logo-wordmark-light.svg" alt="BenchRep" width="320">

Built on PyTorch Lightning, **BenchRep** is an extensible, configuration-driven Python workbench for developing and benchmarking representation learning models in microscopy and beyond.

**Which model learns the most useful representations of your data?** Experiment with architectures and objectives. Explore what your embeddings capture. Benchmark your models against published and pretrained alternatives.

![Training saves checkpoints, prediction exports embeddings and reconstructions, and evaluation produces metrics and figures.](https://raw.githubusercontent.com/uhlmanngroup/BenchRep/v1.0.0a1/docs/assets/workflow-chain-light.svg)

**Independent workflows.** Chain training, prediction, and evaluation, reuse previous runs, or [evaluate external embeddings and reconstructions directly](https://uhlmanngroup.github.io/BenchRep/1.0.0a1/guides/standalone-evaluation/).

**Modular by design.** Mix and match built-in architectural components, datasets, transforms, and losses, or register your own.

**Flexible modeling.** Configure an AE or VAE, assemble multi-input or multitask architectures, or supply your own model.

**Reproducible benchmarking.** Evaluate representations and reconstructions with clustering, probes, metrics, and error maps, with comprehensive provenance tracking throughout.

## Installation

BenchRep requires Python 3.12 or newer. This is an alpha release.

```bash
python -m pip install "benchrep==1.0.0a1"
```

See the [installation guide](https://uhlmanngroup.github.io/BenchRep/1.0.0a1/guides/installation/) for optional dependencies. Leiden clustering requires the separately installed [`benchrep-leiden` plugin](https://pypi.org/project/benchrep-leiden/).

## Try it on MNIST

Train a variational autoencoder (VAE) and see how well its embeddings separate handwritten digits. The example uses the `scverse` extra for UMAP. Run these commands where you want to save the data and results.

```bash
python -m pip install "benchrep[scverse]==1.0.0a1"
python -m benchrep.examples.usage.01_yaml_pipeline
```

The [first tutorial](https://uhlmanngroup.github.io/BenchRep/1.0.0a1/guides/first-workflow-chain/) walks you through the clusters, UMAP plots, and reconstructions.

## Set up your own experiment

Choose a [built-in dataset](https://uhlmanngroup.github.io/BenchRep/1.0.0a1/concepts/data/datasets/#built-in-datasets) such as BBBC037 or OpenCell, or bring your own. Swap encoders and losses, assemble a multitask model, or [supply a pretrained model](https://uhlmanngroup.github.io/BenchRep/1.0.0a1/guides/bring-your-own-model-or-datamodule/).

Configure workflows in YAML or Python. With the `gui` extra, you can also [explore components and export YAML in your browser](https://uhlmanngroup.github.io/BenchRep/1.0.0a1/guides/configure-workflows/).

![BenchRep training wizard showing the VAE configuration and inline documentation.](https://raw.githubusercontent.com/uhlmanngroup/BenchRep/v1.0.0a1/docs/assets/configuration-wizard-light.png)

[Documentation](https://uhlmanngroup.github.io/BenchRep/1.0.0a1/) · [Examples](https://github.com/uhlmanngroup/BenchRep/tree/v1.0.0a1/src/benchrep/examples/usage) · [GitHub](https://github.com/uhlmanngroup/BenchRep) · [Citation](https://github.com/uhlmanngroup/BenchRep/blob/v1.0.0a1/CITATION.cff) · [BSD-3-Clause license](https://github.com/uhlmanngroup/BenchRep/blob/v1.0.0a1/LICENSE)
