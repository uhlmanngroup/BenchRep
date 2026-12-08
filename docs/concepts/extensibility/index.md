# Extensibility

BenchRep offers two main extension routes. **Registration** makes a component selectable by name in configuration, such as a dataset, encoder, or loss. **Runtime overrides** supply a complete model or datamodule when you want to control its implementation directly.

## Choose the extension point

| Intent | Mechanism |
| --- | --- |
| Reuse your implementation by name in configuration | Register a component in a supported registry |
| Change how the complete model trains or predicts | Supply a family-compatible canonical model, or a complete LightningModule through YOYO |
| Control dataset construction, sampling, or batching yourself | Supply a `LightningDataModule` class or instance through an override |
| Attach a callback that needs a live Python object | Pass a callback instance through training's `runtime_callbacks` argument |

Registration keeps BenchRep's construction and execution machinery around the new component. A runtime override replaces that part of construction while retaining the workflow's Trainer, records, and supported exports. Each route has its own interface requirements, described below.

- **[Registries and discovery](discovery.md):** find implementations, aliases, constructor parameters, and extension policies.
- **[Registering components](registration.md):** choose the correct entry type and understand how configuration selects it.
- **[External models and datamodules](runtime-implementations.md):** implement workflow contracts and understand what remains BenchRep's responsibility.

For whole-model and datamodule examples, see [Bring your own model or datamodule](../../guides/bring-your-own-model-or-datamodule.md). For component registration, see [Register external components](../../guides/register-components.md). Callback behavior is covered under [Callbacks and checkpoints](../training/callbacks.md).
