# Registries and discovery

A registry maps configuration names to Python implementations, accepting both canonical names and aliases. BenchRep resolves `name: mlp` through the registry associated with that configuration section. Each registry has its own namespace and calling rules: an encoder named `mlp` and a head named `mlp` are separate entries.

Discovery exposes those choices together with their contracts, so you can inspect what is available before constructing a configuration or implementing an extension.

## Inspect components and configuration separately

[`inspect_registry()`][benchrep.inspect_registry] answers questions about implementations:

```python
from benchrep import inspect_registry

inspect_registry()                  # All registries
inspect_registry("encoder")         # All encoders
inspect_registry("encoder", "mlp")  # MLP encoder
```

The first call lists registries and whether they support external registration or runtime overrides. The second lists a registry's entries; the third shows a particular implementation, including its signature and any declared runtime contract. Component aliases can be used in place of canonical names.

[`inspect_config()`][benchrep.inspect_config] answers questions about the schema that selects and configures those implementations:

```python
from benchrep import inspect_config
from benchrep.assembly.schemas import TrainingConfig, TrainingEncoderConfig

inspect_config(TrainingConfig)
inspect_config(TrainingEncoderConfig)
```

Pass a schema **class**, not a configuration instance. The output describes fields, types, defaults, constraints, and available field documentation.

For example, the encoder schema defines `name` and `params`, while inspecting the selected encoder exposes its constructor signature. BenchRep supplies some constructor arguments internally, so not every argument belongs in `params`. Registering a custom component does not add fields to the workflow schema.
## Use discovery from Python

The inspection functions print readable descriptions. For values you can process programmatically, use [`list_registries()`][benchrep.list_registries] and [`list_registered_components()`][benchrep.list_registered_components]:

```python
from benchrep import list_registries, list_registered_components

registries = list_registries()
encoder_names = list_registered_components("encoder")
encoder_aliases = list_registered_components("encoder", include_aliases=True)
```

The first result maps discovery names to registry-object paths. Component listing returns sorted canonical names, or a mapping from canonical names to their aliases when `include_aliases=True`.

[`inspect_registry()`][benchrep.inspect_registry] and the wizard's registry discovery panel use [`registry_documentation()`][benchrep.discovery.registry.registry_documentation] internally to retrieve descriptions, signatures, extension policies, and contracts as structured data. You can also call it directly for programmatic access; see the [discovery reference](../../reference/registries.md).

## Names, aliases, and availability

Registered component names are normalized by trimming whitespace, lowercasing, and replacing hyphens with underscores. Aliases resolve to the same canonical entry. Resolution uses that canonical name in identifiers such as [loss-term identities](../models/losses.md#identify-and-inspect-contributions).

Discovery reflects the current Python process. Built-ins are initialized when needed, and imported custom registrations appear alongside them. The [component catalogue](../../reference/components.md) documents the built-in set; runtime discovery also includes your additions.

An entry's presence does not establish that every optional dependency or runtime requirement is satisfied. Some implementations load optional dependencies only when constructed or executed. Likewise, a valid signature cannot establish that a particular tensor or dataset will work.

## How discovery gets its information

Registries retain callables or contract wrappers and their canonical names and aliases. [`registry_documentation()`][benchrep.discovery.registry.registry_documentation] combines these with registry-specific metadata describing configuration locations, extension policies, and calling conventions. It reads signatures and docstrings from the implementation and runtime contracts from the wrapper. See the [discovery implementation](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/discovery/registry.py).

This makes registration immediately visible to discovery without constructing the component. The [wizard's documentation panel](../workflows/wizards.md) uses this information alongside schema documentation. If you add a component, a useful constructor docstring and accurate contract therefore improve both Python inspection and the graphical editor.
