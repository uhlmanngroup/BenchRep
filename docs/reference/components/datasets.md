# Built-in datasets

Each dataset returns a sample dictionary containing `x`, `label`, and `sample_id`. The biological datasets also return `metadata`. Shapes below describe the image tensor before configured transforms.

Import these classes from `benchrep.architecture.data`. Their implementations live in [`architecture/data/builtins/`](https://github.com/uhlmanngroup/BenchRep/tree/main/src/benchrep/architecture/data/builtins).

For custom datasets and field-routed transforms, see [Extension interfaces](../interfaces.md#datasets-and-transforms). The [dataset schemas](../schemas/shared.md#datasets) describe their YAML configuration.

::: benchrep.architecture.data.builtins.torchvision.MNISTDataset
    options:
      heading_level: 2
      members:
        - __len__
        - __getitem__
        - validate_sample
      inherited_members: true

::: benchrep.architecture.data.builtins.torchvision.CIFAR10Dataset
    options:
      heading_level: 2
      members:
        - __len__
        - __getitem__
        - validate_sample
      inherited_members: true

::: benchrep.architecture.data.builtins.torchvision.STL10Dataset
    options:
      heading_level: 2
      members:
        - __len__
        - __getitem__
        - validate_sample
      inherited_members: true

::: benchrep.architecture.data.builtins.bbbc010.BBBC010Dataset
    options:
      heading_level: 2
      members:
        - __len__
        - __getitem__
        - validate_sample
      inherited_members: true

::: benchrep.architecture.data.builtins.bbbc037.BBBC037Dataset
    options:
      heading_level: 2
      members:
        - __len__
        - __getitem__
        - validate_sample
      inherited_members: true

::: benchrep.architecture.data.builtins.bbbc048.BBBC048Dataset
    options:
      heading_level: 2
      members:
        - __len__
        - __getitem__
        - validate_sample
      inherited_members: true

::: benchrep.architecture.data.builtins.bbbc051.BBBC051Dataset
    options:
      heading_level: 2
      members:
        - __len__
        - __getitem__
        - validate_sample
      inherited_members: true

::: benchrep.architecture.data.builtins.opencell.OpenCellDataset
    options:
      heading_level: 2
      members:
        - __len__
        - __getitem__
        - validate_sample
      inherited_members: true
