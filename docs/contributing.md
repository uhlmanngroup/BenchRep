# Contributing to BenchRep

Found a bug or a confusing example? We’d love to hear from you. We particularly welcome contributions that build on BenchRep’s existing functionality, such as new datasets, model components, loss functions, and evaluation methods.

## When to open an issue

For **significant changes**, such as a new feature or a change to a shared interface or workflow, please open or join a [GitHub issue](https://github.com/uhlmanngroup/BenchRep/issues) before submitting a pull request (PR). For a self-contained built-in, an early discussion is welcome but optional. A brief description of your use case is enough.

**Reporting a bug?** Include your BenchRep version, expected and actual behavior, and a minimal reproducible example (MRE). A short YAML config or Python script is often enough. If private data, hardware requirements, or intermittent failures make this impractical, share the steps you tried and any relevant errors.

Small fixes and documentation edits can go straight to a PR. For bug fixes, include a regression test whenever possible.

## Add a built-in

Start with the relevant implementation section in [Concepts & design](concepts/index.md). Use the [codebase map](concepts/codebase-map.md#common-changes) to find a similar component and its tests.

[Workflow implementation](concepts/workflows/workflow-anatomy.md) shows how a component goes from configuration to execution. Trace the relevant schemas, resolvers, builders, and validation checks, then [follow the change](concepts/codebase-map.md#follow-a-change-through-related-code) through any affected wizard fields, exports, manifests, and provenance records.

When [registering external components](guides/register-components.md), use the public `register()` method in your own script. When contributing a built-in, use the corresponding registry’s private `_register_builtin()` method in [`builtins.py`](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/assembly/registries/builtins.py).

??? example "Dataset"
    Follow [BBBC048](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/architecture/data/builtins/bbbc048.py) to implement a [`BaseDataset`][benchrep.architecture.data.datasets.BaseDataset] subclass that returns a [sample dictionary](concepts/data/datasets.md#a-sample-becomes-a-batch). Associate its registered name with a configuration schema. Preserve official splits where available. Otherwise, leave splitting to the user.

    - **Class docstring.** Cite the original study, link to a reliable download source and the dataset license, and describe sample fields and splits. Explain how any labels were assigned and at what level (e.g. per cell or per well).
    - **Schema.** Document parameters, defaults, and constraints.
    - **Docs.** Add a table entry and short description to [Datasets and sample structure](concepts/data/datasets.md#built-in-datasets). Include the [class](reference/components/datasets.md) and [schema](reference/schemas/shared.md#datasets) in the reference.

??? example "Encoder, decoder, or head"
    Declare the PyTorch module’s input ports and output structure in [`ArchitectureComponent`][benchrep.architecture.composite_model_component_contracts.ArchitectureComponent]. See the [MLP encoder registration](concepts/models/component-contracts.md#example-the-built-in-mlp-encoder). Test shapes and connections in each [supported model family](concepts/models/component-contracts.md#how-model-families-use-the-contract). For example, canonical models use the encoder’s `output_dim` to configure downstream components.

??? example "Loss function"
    Choose a [loss role](concepts/models/losses.md#loss-roles-select-registries) and register the module class as a [`LossComponent`][benchrep.architecture.losses.composite_model_contracts.LossComponent] in that role’s registry. For example, a [canonical reconstruction loss](guides/register-components.md#extend-a-loss-role) takes `(reconstruction, target)` and returns a scalar tensor. To support it in Composite models, declare its [input ports](concepts/models/losses.md#wire-composite-losses). Test the loss value and gradients on a small batch.

??? example "Evaluation metric"
    Match the [metric group’s inputs](concepts/evaluation/metrics.md#what-each-metric-group-measures). Wrap the callable in [`EvaluationMetric`](concepts/evaluation/metrics.md#result-contracts) and declare its result kind and, for vectors, its axis. For a reconstruction metric, follow [MAE](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/evaluation/reconstructions/reconstruction_metrics.py) and test a pair of images whose score you can calculate by hand.

??? example "Predictability probe"
    Specify supported tasks, fixed parameters, and tunable parameters in the [evaluation schema](reference/schemas/evaluation.md) and resolver. Register a [probe builder](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/evaluation/embeddings/predictability_probes.py) that returns the estimator and tuning grid. Keep preprocessing inside the estimator pipeline so [cross-validation](concepts/evaluation/predictability.md#implementation) fits it on each training fold.

??? example "Clustering method"
    Follow [KMeans](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/evaluation/embeddings/clustering.py) to add a method directly to BenchRep. The [`benchrep-leiden` plugin](guides/installation.md#optional-dependencies) is distributed separately for licensing reasons.

    Connect the callable to the [evaluation schema](reference/schemas/evaluation.md), resolver, and [pipeline](concepts/evaluation/inputs.md#construct-the-pipelines). Store assignments in `adata.obs`, include all [output keys](concepts/evaluation/reductions-clustering.md#choose-output-keys) in collision checks, and test downstream clustering metrics.

## Open a pull request

1. Fork [BenchRep](https://github.com/uhlmanngroup/BenchRep), clone your fork, and branch from `main`. Install your local copy in [editable mode](guides/installation.md#install-for-development).
2. Run focused tests as you work. Update the relevant docs and preview them with `zensical serve`.
3. Before opening a PR, run the **full standard test suite** from the repository root.

    ```bash
    python -m pytest
    ```

    We also encourage running the optional usage-example tests, especially for workflow changes. See the [usage-example README](https://github.com/uhlmanngroup/BenchRep/blob/main/tests/usage/README.md) for dependencies, downloads, and options for selecting examples and devices.

    ```bash
    python -m pytest tests/usage --run-usage-examples
    ```

4. Open a [pull request](https://github.com/uhlmanngroup/BenchRep/pulls) against `main`. Tell us what changed, why it helps, and how you tested it. Link any related issue.
