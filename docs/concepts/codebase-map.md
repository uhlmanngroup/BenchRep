# Codebase map

Use this page to locate feature implementations, related code, and the tests that cover them. For the order of operations within a run, see [Workflow implementation](workflows/workflow-anatomy.md). If you’re preparing a pull request, see [Contributing](../contributing.md).

## Common changes

For custom components used in your own experiments, start with [Registering components](extensibility/registration.md) or [External models and datamodules](extensibility/runtime-implementations.md). The following table covers changes to BenchRep itself.

| Change | Start here | Relevant tests |
| --- | --- | --- |
| Configuration fields, defaults, or inheritance | The workflow's [schema](https://github.com/uhlmanngroup/BenchRep/tree/main/src/benchrep/assembly/schemas), its [resolver](https://github.com/uhlmanngroup/BenchRep/tree/main/src/benchrep/assembly/resolvers), and the builder or function consuming the resolved setting | [Assembly tests](https://github.com/uhlmanngroup/BenchRep/tree/main/tests/unit/assembly) and [resolved-config round trips](https://github.com/uhlmanngroup/BenchRep/blob/main/tests/integration/test_resolved_config_roundtrip.py) |
| A built-in architecture, loss, or transform | Its implementation under [architecture/](https://github.com/uhlmanngroup/BenchRep/tree/main/src/benchrep/architecture) and its entry in [builtins.py](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/assembly/registries/builtins.py) | [Component tests](https://github.com/uhlmanngroup/BenchRep/tree/main/tests/unit/architecture) and [registry tests](https://github.com/uhlmanngroup/BenchRep/tree/main/tests/unit/assembly/registries) |
| A built-in dataset | Its implementation in [architecture/data/builtins/](https://github.com/uhlmanngroup/BenchRep/tree/main/src/benchrep/architecture/data/builtins), its [configuration schema](../reference/schemas/shared.md#datasets), and its registration in [registries/builtins.py](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/assembly/registries/builtins.py) | [Dataset tests](https://github.com/uhlmanngroup/BenchRep/tree/main/tests/unit/architecture/data) and [registry tests](https://github.com/uhlmanngroup/BenchRep/tree/main/tests/unit/assembly/registries) |
| Composite connections or loss routing | The [Composite resolver](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/assembly/resolvers/composite_model_resolver.py), [loss resolver](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/assembly/resolvers/loss_resolver.py), and [model executor](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/architecture/models/composite.py) | [Resolver tests](https://github.com/uhlmanngroup/BenchRep/tree/main/tests/unit/assembly/resolvers), [runtime contracts](https://github.com/uhlmanngroup/BenchRep/blob/main/tests/unit/architecture/test_composite_runtime_contracts.py), and [model equivalence](https://github.com/uhlmanngroup/BenchRep/blob/main/tests/integration/test_composite_and_canonical_model_equivalence.py) |
| Data preparation, transforms, or dataloaders | [architecture/data/](https://github.com/uhlmanngroup/BenchRep/tree/main/src/benchrep/architecture/data) and [data_builder.py](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/assembly/builders/data_builder.py) | [Data tests](https://github.com/uhlmanngroup/BenchRep/tree/main/tests/unit/architecture/data) and [end-to-end workflows](https://github.com/uhlmanngroup/BenchRep/blob/main/tests/integration/test_end_to_end.py) |
| Accepted external models, batches, or prediction outputs | [interfaces/](https://github.com/uhlmanngroup/BenchRep/tree/main/src/benchrep/interfaces) and the workflow validators under [runtime/](https://github.com/uhlmanngroup/BenchRep/tree/main/src/benchrep/runtime) | [Runtime validation](https://github.com/uhlmanngroup/BenchRep/tree/main/tests/unit/runtime), [canonical overrides](https://github.com/uhlmanngroup/BenchRep/blob/main/tests/integration/test_runtime_overrides.py), and [YOYO workflows](https://github.com/uhlmanngroup/BenchRep/blob/main/tests/integration/test_yoyo_workflows.py) |
| Prediction export selection or artifact contents | The [prediction resolver](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/assembly/resolvers/prediction_config_resolver.py) selects outputs; [prediction_exports.py](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/records/prediction_exports.py) collects and writes them | [Reconstruction pair selection](https://github.com/uhlmanngroup/BenchRep/blob/main/tests/unit/records/test_reconstruction_pair_selection.py) and [end-to-end exports](https://github.com/uhlmanngroup/BenchRep/blob/main/tests/integration/test_end_to_end.py) |
| Evaluation computation, plotting, or exports | The relevant module under [evaluation/](https://github.com/uhlmanngroup/BenchRep/tree/main/src/benchrep/evaluation), [pipeline assembly](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/evaluation/pipelines.py), and [evaluation_exports.py](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/records/evaluation_exports.py) | [Evaluation tests](https://github.com/uhlmanngroup/BenchRep/tree/main/tests/unit/evaluation), [export handling](https://github.com/uhlmanngroup/BenchRep/blob/main/tests/unit/records/test_evaluation_exports.py), and [artifact integrity](https://github.com/uhlmanngroup/BenchRep/blob/main/tests/unit/records/test_evaluation_artifact_integrity.py) |
| Failure handling, statuses, or provenance | The affected [workflow](https://github.com/uhlmanngroup/BenchRep/tree/main/src/benchrep/workflows), [status builders](https://github.com/uhlmanngroup/BenchRep/tree/main/src/benchrep/runtime/status), and [manifest writers](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/records/manifests.py) | [Prediction failures](https://github.com/uhlmanngroup/BenchRep/blob/main/tests/integration/test_prediction_failure_reporting.py), [evaluation statuses](https://github.com/uhlmanngroup/BenchRep/blob/main/tests/unit/evaluation/test_status.py), and [end-to-end records](https://github.com/uhlmanngroup/BenchRep/blob/main/tests/integration/test_end_to_end.py) |
| Wizard fields or editing behavior | [gui/rules/](https://github.com/uhlmanngroup/BenchRep/tree/main/src/benchrep/gui/rules) for workflow-specific behavior; [gui/shared/](https://github.com/uhlmanngroup/BenchRep/tree/main/src/benchrep/gui/shared) for common editor behavior | [Wizard tests](https://github.com/uhlmanngroup/BenchRep/tree/main/tests/gui); see also [Wizard implementation](workflows/wizard-architecture.md) |

## Follow a change through related code

For a configuration change, trace the field from its schema through resolution to the specification consumed by a builder, analysis function, or exporter. Where relevant, follow its effects into saved configurations, manifests, and status reports. Search for both the configuration field and its resolved attribute: their names and structures can differ.

Check the intended behavior for [omitted, null, and empty values](workflows/configuration.md#omitted-null-and-empty-are-different-inputs), including inheritance where applicable. Update any affected wizard rules and documentation.

Use focused tests for validation and computation, and integration tests for behavior spanning construction, execution, or linked workflows. For example, a prediction-inheritance change can be checked with:

```bash
python -m pytest \
  tests/unit/assembly/resolvers/test_prediction_config_resolver.py \
  tests/integration/test_resolved_config_roundtrip.py
```

Shared test inputs live in [tests/fixtures/](https://github.com/uhlmanngroup/BenchRep/tree/main/tests/fixtures). The [CI workflow](https://github.com/uhlmanngroup/BenchRep/blob/main/.github/workflows/ci.yml) defines the broader test matrix and installed-package checks.

## Browse by responsibility

Expand a directory to see its main responsibilities. Links open the source repository.

<div class="br-code-map">
  <details open>
    <summary><code>src/benchrep/</code>: the installed Python package.</summary>
    <div class="br-branch">
      <a class="br-browse" href="https://github.com/uhlmanngroup/BenchRep/tree/main/src/benchrep">Browse directory</a>
      <p class="br-leaf"><a href="https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/__init__.py"><code>__init__.py</code></a>: exposes the package-level public API.</p>
      <details>
        <summary><code>workflows/</code>: public entrypoints, execution order, and returned result objects.</summary>
        <div class="br-branch">
          <a class="br-browse" href="https://github.com/uhlmanngroup/BenchRep/tree/main/src/benchrep/workflows">Browse directory</a>
          <p class="br-leaf"><a href="https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/workflows/train.py"><code>train.py</code></a>: family-specific training entrypoints and the shared fitting workflow.</p>
          <p class="br-leaf"><a href="https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/workflows/predict.py"><code>predict.py</code></a>: model loading, inference, output validation, and export coordination.</p>
          <p class="br-leaf"><a href="https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/workflows/evaluate.py"><code>evaluate.py</code></a>: artifact loading, analysis pipelines, and evaluation finalization.</p>
        </div>
      </details>
      <details>
        <summary><code>assembly/</code>: configuration, resolved specifications, and object construction.</summary>
        <div class="br-branch">
          <a class="br-browse" href="https://github.com/uhlmanngroup/BenchRep/tree/main/src/benchrep/assembly">Browse directory</a>
          <p class="br-leaf"><a href="https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/assembly/config.py"><code>config.py</code></a>: configuration composition, section replacements, and validated updates.</p>
          <p class="br-leaf"><a href="https://github.com/uhlmanngroup/BenchRep/tree/main/src/benchrep/assembly/schemas"><code>schemas/</code></a>: Pydantic fields, defaults, and configuration validation.</p>
          <p class="br-leaf"><a href="https://github.com/uhlmanngroup/BenchRep/tree/main/src/benchrep/assembly/resolvers"><code>resolvers/</code></a>: effective settings, inheritance, component selection, and resolved run, graph, loss, and export specifications.</p>
          <p class="br-leaf"><a href="https://github.com/uhlmanngroup/BenchRep/tree/main/src/benchrep/assembly/builders"><code>builders/</code></a>: construction of models, data, losses, and trainers, including deferred optimizer and scheduler factories.</p>
          <p class="br-leaf"><a href="https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/assembly/registries/core.py"><code>registries/core.py</code></a>: registry behavior, entry validation, and external-registration policies.</p>
          <p class="br-leaf"><a href="https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/assembly/registries/builtins.py"><code>registries/builtins.py</code></a>: built-in registrations, aliases, and contracts.</p>
        </div>
      </details>
      <details>
        <summary><code>architecture/</code>: model, component, loss, and data implementations.</summary>
        <div class="br-branch">
          <a class="br-browse" href="https://github.com/uhlmanngroup/BenchRep/tree/main/src/benchrep/architecture">Browse directory</a>
          <p class="br-leaf"><a href="https://github.com/uhlmanngroup/BenchRep/tree/main/src/benchrep/architecture/models"><code>models/</code></a>: concrete autoencoder, VAE, and Composite computation and Lightning hooks.</p>
          <p class="br-leaf"><a href="https://github.com/uhlmanngroup/BenchRep/tree/main/src/benchrep/architecture/encoders"><code>encoders/</code></a>, <a href="https://github.com/uhlmanngroup/BenchRep/tree/main/src/benchrep/architecture/decoders"><code>decoders/</code></a>, and <a href="https://github.com/uhlmanngroup/BenchRep/tree/main/src/benchrep/architecture/heads"><code>heads/</code></a>: reusable architecture modules.</p>
          <p class="br-leaf"><a href="https://github.com/uhlmanngroup/BenchRep/tree/main/src/benchrep/architecture/losses"><code>losses/</code></a>: loss computations, contracts, weighted terms, and weight schedules.</p>
          <p class="br-leaf"><a href="https://github.com/uhlmanngroup/BenchRep/tree/main/src/benchrep/architecture/data"><code>data/</code></a> contains the dataset interface and transform wrapper in <a href="https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/architecture/data/datasets.py"><code>datasets.py</code></a>, shared download and subsetting helpers, transforms, and the datamodule.</p>
          <p class="br-leaf"><a href="https://github.com/uhlmanngroup/BenchRep/tree/main/src/benchrep/architecture/data/builtins"><code>data/builtins/</code></a> contains the torchvision adapters in <a href="https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/architecture/data/builtins/torchvision.py"><code>torchvision.py</code></a> and one module per biological dataset, including its dataset-specific helpers.</p>
          <p class="br-leaf"><a href="https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/architecture/composite_model_component_contracts.py"><code>composite_model_component_contracts.py</code></a>: component input ports and result contracts.</p>
          <p class="br-leaf"><a href="https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/architecture/composite_model_roles.py"><code>composite_model_roles.py</code></a>: declared roles and their tensor structures.</p>
        </div>
      </details>
      <p class="br-leaf"><a href="https://github.com/uhlmanngroup/BenchRep/tree/main/src/benchrep/interfaces"><code>interfaces/</code></a>: model-family definitions, whole-model bases, batch and prediction contracts, and annotation checks.</p>
      <details>
        <summary><code>runtime/</code>: execution checks, run paths, and status reports.</summary>
        <div class="br-branch">
          <a class="br-browse" href="https://github.com/uhlmanngroup/BenchRep/tree/main/src/benchrep/runtime">Browse directory</a>
          <p class="br-leaf"><a href="https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/runtime/train_run_validation.py"><code>train_run_validation.py</code></a>: training compatibility checks and checkpoint validation.</p>
          <p class="br-leaf"><a href="https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/runtime/predict_run_validation.py"><code>predict_run_validation.py</code></a>: prediction compatibility, checkpoint inputs, and returned-output validation.</p>
          <p class="br-leaf"><a href="https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/runtime/evaluate_run_validation.py"><code>evaluate_run_validation.py</code></a>: evaluation artifact loading, validation, and dependency checks.</p>
          <p class="br-leaf"><a href="https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/runtime/run_context.py"><code>run_context.py</code></a>: run identity and conventional output paths.</p>
          <p class="br-leaf"><a href="https://github.com/uhlmanngroup/BenchRep/tree/main/src/benchrep/runtime/status"><code>status/</code></a>: operation outcomes and workflow status aggregation.</p>
        </div>
      </details>
      <details>
        <summary><code>records/</code>: artifact exports and persistent run records.</summary>
        <div class="br-branch">
          <a class="br-browse" href="https://github.com/uhlmanngroup/BenchRep/tree/main/src/benchrep/records">Browse directory</a>
          <p class="br-leaf"><a href="https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/records/prediction_exports.py"><code>prediction_exports.py</code></a>: AnnData and reconstruction-bundle exports.</p>
          <p class="br-leaf"><a href="https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/records/evaluation_exports.py"><code>evaluation_exports.py</code></a>: evaluated data, metrics, figures, TIFFs, and export outcomes.</p>
          <p class="br-leaf"><a href="https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/records/manifests.py"><code>manifests.py</code></a>: stage manifests and upstream provenance.</p>
          <p class="br-leaf"><a href="https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/records/configs.py"><code>configs.py</code></a> and <a href="https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/records/logs.py"><code>logs.py</code></a>: configuration snapshots and workflow logs.</p>
          <p class="br-leaf"><a href="https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/records/runtime_environment.py"><code>runtime_environment.py</code></a>: software, hardware, and execution-setting records.</p>
          <p class="br-leaf"><a href="https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/records/architecture.py"><code>architecture.py</code></a>: model-structure recording and graph exports.</p>
        </div>
      </details>
      <details>
        <summary><code>evaluation/</code>: analysis computation and plotting.</summary>
        <div class="br-branch">
          <a class="br-browse" href="https://github.com/uhlmanngroup/BenchRep/tree/main/src/benchrep/evaluation">Browse directory</a>
          <p class="br-leaf"><a href="https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/evaluation/anndata_keys.py"><code>anndata_keys.py</code></a> checks AnnData output keys and protects input annotations.</p>
          <p class="br-leaf"><a href="https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/evaluation/pipelines.py"><code>pipelines.py</code></a>: step objects, dependencies, pipeline construction, and execution.</p>
          <p class="br-leaf"><a href="https://github.com/uhlmanngroup/BenchRep/tree/main/src/benchrep/evaluation/embeddings"><code>embeddings/</code></a>: reductions, clustering, metrics, predictability probes, and plots.</p>
          <p class="br-leaf"><a href="https://github.com/uhlmanngroup/BenchRep/tree/main/src/benchrep/evaluation/reconstructions"><code>reconstructions/</code></a>: bundle loading, reconstruction metrics, error maps, and grids.</p>
          <p class="br-leaf"><a href="https://github.com/uhlmanngroup/BenchRep/tree/main/src/benchrep/evaluation/metrics"><code>metrics/</code></a>: registered metric contracts, execution, and result normalization.</p>
        </div>
      </details>
      <p class="br-leaf"><a href="https://github.com/uhlmanngroup/BenchRep/tree/main/src/benchrep/inspection"><code>inspection/</code></a>: gradient measurements for selected losses and model parameters.</p>
      <p class="br-leaf"><a href="https://github.com/uhlmanngroup/BenchRep/tree/main/src/benchrep/discovery"><code>discovery/</code></a>: schema and registry descriptions used by Python inspection and the wizard.</p>
      <details>
        <summary><code>gui/</code>: configuration wizards.</summary>
        <div class="br-branch">
          <a class="br-browse" href="https://github.com/uhlmanngroup/BenchRep/tree/main/src/benchrep/gui">Browse directory</a>
          <p class="br-leaf"><a href="https://github.com/uhlmanngroup/BenchRep/tree/main/src/benchrep/gui/rules"><code>rules/</code></a>: workflow-specific fields, choices, and review behavior.</p>
          <p class="br-leaf"><a href="https://github.com/uhlmanngroup/BenchRep/tree/main/src/benchrep/gui/shared"><code>shared/</code></a>: editor state, forms, validation, review, and configuration export.</p>
        </div>
      </details>
      <details>
        <summary><code>examples/</code>: runnable examples and their inputs.</summary>
        <div class="br-branch">
          <a class="br-browse" href="https://github.com/uhlmanngroup/BenchRep/tree/main/src/benchrep/examples">Browse directory</a>
          <p class="br-leaf"><a href="https://github.com/uhlmanngroup/BenchRep/tree/main/src/benchrep/examples/usage"><code>usage/</code></a>: scripts using the public API.</p>
          <p class="br-leaf"><a href="https://github.com/uhlmanngroup/BenchRep/tree/main/src/benchrep/examples/configs"><code>configs/</code></a>: example YAML configurations.</p>
          <p class="br-leaf"><a href="https://github.com/uhlmanngroup/BenchRep/tree/main/src/benchrep/examples/artifact_generation"><code>artifact_generation/</code></a>: preparation of standalone evaluation inputs.</p>
        </div>
      </details>
    </div>
  </details>
  <details>
    <summary><code>tests/</code>: focused, integration, interface, and packaging checks.</summary>
    <div class="br-branch">
      <a class="br-browse" href="https://github.com/uhlmanngroup/BenchRep/tree/main/tests">Browse directory</a>
      <p class="br-leaf"><a href="https://github.com/uhlmanngroup/BenchRep/tree/main/tests/unit"><code>unit/</code></a>: configuration, component, analysis, validation, and export behavior.</p>
      <p class="br-leaf"><a href="https://github.com/uhlmanngroup/BenchRep/tree/main/tests/integration"><code>integration/</code></a>: linked workflows, overrides, model equivalence, and configuration round trips.</p>
      <p class="br-leaf"><a href="https://github.com/uhlmanngroup/BenchRep/tree/main/tests/fixtures"><code>fixtures/</code></a>: shared datasets, models, configurations, and registrations.</p>
      <p class="br-leaf"><a href="https://github.com/uhlmanngroup/BenchRep/tree/main/tests/gui"><code>gui/</code></a>: wizard editing and review behavior.</p>
      <p class="br-leaf"><a href="https://github.com/uhlmanngroup/BenchRep/tree/main/tests/docs"><code>docs/</code></a>: public API and schema-reference metadata.</p>
      <p class="br-leaf"><a href="https://github.com/uhlmanngroup/BenchRep/tree/main/tests/usage"><code>usage/</code></a>: execution of runnable examples.</p>
      <p class="br-leaf"><a href="https://github.com/uhlmanngroup/BenchRep/tree/main/tests/packaging"><code>packaging/</code></a>: installed distributions and bundled examples.</p>
    </div>
  </details>
  <details>
    <summary><code>docs/</code> and <code>docs_support/</code>: documentation content and rendering.</summary>
    <div class="br-branch">
      <p class="br-leaf"><a href="https://github.com/uhlmanngroup/BenchRep/tree/main/docs/guides"><code>docs/guides/</code></a>: tutorials and worked examples.</p>
      <p class="br-leaf"><a href="https://github.com/uhlmanngroup/BenchRep/tree/main/docs/concepts"><code>docs/concepts/</code></a>: behavior, design, and implementation explanations.</p>
      <p class="br-leaf"><a href="https://github.com/uhlmanngroup/BenchRep/tree/main/docs/reference"><code>docs/reference/</code></a>: public API and schema-reference pages.</p>
      <p class="br-leaf"><a href="https://github.com/uhlmanngroup/BenchRep/tree/main/docs_support/extensions"><code>docs_support/extensions/</code></a>: schema and component-catalogue generation.</p>
      <p class="br-leaf"><a href="https://github.com/uhlmanngroup/BenchRep/tree/main/docs_support/templates"><code>docs_support/templates/</code></a>: API and schema rendering templates.</p>
    </div>
  </details>
  <p class="br-leaf"><a href="https://github.com/uhlmanngroup/BenchRep/blob/main/CITATION.cff"><code>CITATION.cff</code></a> provides the metadata for citing BenchRep.</p>
  <p class="br-leaf"><a href="https://github.com/uhlmanngroup/BenchRep/blob/main/mkdocs.yml"><code>mkdocs.yml</code></a>: documentation navigation and build configuration.</p>
  <p class="br-leaf"><a href="https://github.com/uhlmanngroup/BenchRep/blob/main/pyproject.toml"><code>pyproject.toml</code></a>: package metadata, dependencies, optional extras, test settings, and packaging rules.</p>
  <p class="br-leaf"><a href="https://github.com/uhlmanngroup/BenchRep/tree/main/.github/workflows"><code>.github/workflows/</code></a>: CI, distribution checks, and documentation publishing.</p>
</div>