# Concepts & design

Explore how BenchRep interprets configurations, builds models, runs workflows, and records their results. Each section begins with an introductory **overview**, followed by **section pages** explaining how its features work and how to use them.

For a detailed technical look at BenchRep’s internal infrastructure, see **Workflow implementation** under **Workflows & configuration**. It follows a run chronologically from configuration processing to final records and returned results, explaining how the entrypoint coordinates multiple layers of validation, resolution, component construction, source loading, execution, artifact export, bookkeeping, and finalization.

For runnable examples, see [Tutorials](../guides/index.md). To find the code behind a feature, open the [Codebase map](codebase-map.md).

- **[Workflows & configuration](workflows/index.md):** How workflow inputs are assembled, interpreted, and edited.
- **[Data](data/index.md):** How datasets, transforms, and datamodules supply data to a workflow.
- **[Models & objectives](models/index.md):** How model families construct or accept models and define learning objectives.
- **[Training](training/index.md):** How training is controlled, monitored, and recorded.
- **[Prediction](prediction/index.md):** How checkpoints or supplied models become exported representations.
- **[Evaluation](evaluation/index.md):** How model outputs are analyzed, scored, and visualized.
- **[Results & provenance](results/index.md):** Which outputs are produced, where they live, and what they mean.
- **[Extensibility](extensibility/index.md):** How to discover registered components and supply your own implementations.
- **[Codebase map](codebase-map.md):** Browse the repository by responsibility, follow a feature across packages, and find the source and tests for a change.
