# Datasets and sample structure

BenchRep datasets follow the standard PyTorch `Dataset` interface with `__len__()` and `__getitem__()` methods. [`BaseDataset`][benchrep.architecture.data.datasets.BaseDataset] subclasses PyTorch’s `Dataset` and requires dictionary samples, with a static [`validate_sample()`][benchrep.architecture.data.datasets.BaseDataset.validate_sample] helper to check this format.

To use your own data through configuration, implement or adapt your dataset as a `BaseDataset` subclass, register it, and select its name in your config. The built-in datasets use the same mechanism. See [Register external components](../../guides/register-components.md#adapt-an-external-dataset) for an example.

## Built-in datasets

BenchRep includes toy datasets from torchvision for prototyping workflows and biological images from the [Broad Bioimage Benchmark Collection (BBBC)](https://bbbc.broadinstitute.org/) and [OpenCell](https://opencell.sf.czbiohub.org/) for benchmarking microscopy representations.

Every built-in dataset returns an image tensor (`x`), an integer `label` and a `sample_id`. The biological datasets also return a `metadata` dictionary. Select a dataset name to see its class reference.

| Dataset | One sample                                                             | Samples | Default label                       |
| --- |------------------------------------------------------------------------| ---: |-------------------------------------|
| [MNIST][benchrep.architecture.data.builtins.torchvision.MNISTDataset] | Grayscale digit<br>1 × 28 × 28                                         | 70,000 | 10 digits                           |
| [CIFAR-10][benchrep.architecture.data.builtins.torchvision.CIFAR10Dataset] | RGB image<br>3 × 32 × 32                                               | 60,000 | 10 object classes                   |
| [STL-10][benchrep.architecture.data.builtins.torchvision.STL10Dataset] | RGB image<br>3 × 96 × 96                                               | 113,000 | 10 object classes<br>13,000 labeled |
| [BBBC010][benchrep.architecture.data.builtins.bbbc010.BBBC010Dataset] | *C. elegans* well or masked worm crop<br>1 × 520 × 696 or 1 × 160 × 160 | 100 wells<br>1,407 worms | 2 expected well phenotypes |
| [BBBC037][benchrep.architecture.data.builtins.bbbc037.BBBC037Dataset] | Field of view (FOV)<br>Cell Painting on U2OS cells<br>5 × 1080 × 1080  | 9,251 | 29 pathways <sup>1</sup>                        |
| [BBBC048][benchrep.architecture.data.builtins.bbbc048.BBBC048Dataset] | Single Jurkat cell<br>Imaging flow cytometry<br>2 × 66 × 66            | 32,266 | 7 cell-cycle phases                 |
| [BBBC051][benchrep.architecture.data.builtins.bbbc051.BBBC051Dataset] | Renal tissue nuclear crop (DAPI)<br>Confocal microscopy<br>1 × 32 × 32 | 232,429 | 8 cell types                        |
| [OpenCell][benchrep.architecture.data.builtins.opencell.OpenCellDataset] | HEK293T FOV<br>2 × 600 × 600 | 4,162 | 17 protein localizations |

*<sup>1</sup> The term "pathway" follows the terminology of the original dataset and encompasses signaling pathways (e.g. MAPK), cellular processes (e.g. autophagy), metabolic processes (e.g. oxidative phosphorylation), stress responses (e.g. ER stress) and functional protein classes (e.g. transcription factors).*

Shapes are channels × height × width with default settings, before [transforms](transforms.md). Counts cover all available splits. For BBBC037, counts reflect the default selection of fields with pathway annotations. For BBBC051, each nucleus is counted once, provided both masked and contextual crops are available. OpenCell counts include fields with one grade 3 localization. Download sizes below exclude extracted files.

### Toy datasets

The torchvision adapters return `uint8` images. Use a transform pipeline for conversion to floating point, scaling and normalization. The first download includes all splits.

- **[MNIST](https://keras.io/api/datasets/mnist/)** (11 MiB) has 60,000 training and 10,000 test images. [LeCun et al. (1998)](https://doi.org/10.1109/5.726791) · [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)
- **[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html)** (163 MiB) has 50,000 training and 10,000 test images. [Krizhevsky (2009)](https://www.cs.toronto.edu/~kriz/learning-features-2009-TR.pdf)
- **[STL-10](https://cs.stanford.edu/~acoates/stl10/)** (2.46 GiB) has 5,000 training and 8,000 test images, plus 100,000 unlabeled images for representation learning. The `unlabeled` split uses `label=-1`. The `train+unlabeled` split combines these images with the training set. [Coates et al. (2011)](https://proceedings.mlr.press/v15/coates11a.html)

For CIFAR-10 and STL-10, consult the linked dataset sources for usage and attribution terms.

### Biological datasets

#### BBBC010 · *C. elegans* live/dead assay

Compare whole wells or individual worms after exposure to *Enterococcus faecalis*. The default `sample_level: image` returns one brightfield image per well. Set `sample_level: worm` for masked single-worm crops. To include the fluorescence readout used in the original survival assay, set `channels: [brightfield, sytox]`.

- BenchRep assigns **well-level labels** from the control layout. The 52 ampicillin-treated wells (columns 1–12) are labeled `mostly_live` (1) and the 48 untreated wells (columns 13–24) are labeled `mostly_dead` (0).
- `metadata` includes `well`, `treatment` and `well_label`. Each crop also carries its source `worm_id`.
- There is **no predefined split**. Use `filters.wells.exclude` to hold out wells during training and `filters.wells.include` to select those wells for prediction.
- The image archive is about **66 MiB**. Worm samples also require the individual masks (**2.7 MiB**). BenchRep extracts only the selected wells and channels.

!!! note "Channel assignments"
    The [BBBC010 description](https://bbbc.broadinstitute.org/BBBC010) incorrectly identifies channels 1 and 2 as brightfield and GFP, respectively. In the downloadable v2 archive, `w1` corresponds to SYTOX Orange fluorescence and `w2` to brightfield. BenchRep follows the acquisition metadata embedded in the TIFFs, consistent with the imaging modalities described by [Moy et al. (2009)](https://doi.org/10.1021/cb900084y).

!!! warning "Weak supervision for individual worms"
    Each worm inherits its well's label. [Moy et al. (2009), Fig. 1b](https://doi.org/10.1021/cb900084y) show that both control conditions can contain a mix of live and dead worms. [ShapeEmbed, Fig. 9](https://arxiv.org/abs/2507.01009) illustrates how individual worm shapes can disagree with the experimental labels. A probe scored against these labels measures agreement with the well condition. Individual viability remains unknown.

    **Keep wells disjoint across splits.** The default `val_fraction` splits individual samples, so crops from the same well can appear in both sets. For validation by well, supply [separate training and validation datasets](datamodules.md#supply-your-own-partitions-or-loaders) with `val_fraction: 0`. For [predictability probes](../evaluation/predictability.md#estimate-performance-on-held-out-observations), use `stratified_group_kfold` with `group_key: well`.

    To train without validation, set both `datamodule.val_fraction: 0` and `trainer.limit_val_batches: 0`. Choose a training metric for checkpointing and disable any callbacks that require validation metrics.

[BBBC010](https://bbbc.broadinstitute.org/BBBC010) · [Moy et al. (2009)](https://doi.org/10.1021/cb900084y) · [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)

#### BBBC037 · Gene overexpression in U2OS cells

Use five-channel Cell Painting images to compare **morphological responses to genetic perturbations**. The default selection covers 205 constructs and 148 genes across five 384-well replicate plates, imaged over up to nine FOVs per well.

- Each FOV inherits the **pathway label** of the construct in its well. Individual cells have no separate labels.
- `metadata` includes the plate, well, well ID, site, well role, gene, construct, Broad sample ID and pathway.
- There is **no predefined split**. Depending on the benchmarking objective, you could, for example, hold out plates to assess generalization across experimental replicates or genes to assess generalization to unseen perturbations.
- BenchRep downloads only the selected fields and channels. The default selection requires about **101 GiB**.

[BBBC037](https://bbbc.broadinstitute.org/BBBC037) · [Rohban et al. (2017)](https://doi.org/10.7554/eLife.24060) · [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)

#### BBBC048 · Cell cycle in Jurkat cells

Use brightfield and darkfield images from imaging flow cytometry to assess how well a representation captures **cell-cycle progression**.

- The researchers assigned **cell-cycle labels** using propidium iodide (PI) to measure DNA content and MPM2 staining to identify mitotic cells. For label-free prediction, keep the default channels. Adding `PI` gives the model access to a signal used to establish ground truth. MPM2 is not available.
- `metadata` retains the original `phase` and the `class_name` for the chosen `label_mode`. The default `seven_class` preserves all phases. Use `five_class` to collapse G1, S and G2 into Interphase or `four_class` to collapse the mitotic stages into Mitosis.
- The authors' [DeepFlow lists](https://github.com/theislab/deepflow/tree/bf8477c0b94477c5df394169e45242d1d524348d/records) define the **training and test splits**. Select `train` for 29,039 cells or `test` for 3,227. The default `all` includes both. BenchRep counts each ID once, even when the training list repeats it.
- BenchRep downloads the [authors' copy of `CellCycle.zip`](https://github.com/theislab/deepflow#access-the-data) (about **172 MiB**), plus the requested split list, if any. It extracts only selected cells and channels.

!!! note "Rare phases and duplicate images"
    Only 15 cells are in anaphase, including two in the test split. Check phase counts before subsetting or running cross-validation.

    G1 cells `1336` and `1337` have byte-identical images. BenchRep retains both source IDs. Both belong to the training split. If you reserve a validation subset, check that the two images stay together.

[BBBC048](https://bbbc.broadinstitute.org/BBBC048) · [Eulenberg et al. (2017)](https://doi.org/10.1038/s41467-017-00623-3) · [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/)

#### BBBC051 · Human kidney cortex nuclei

Test how well **nuclear morphology predicts cell type**. By default, BenchRep returns a maximum intensity projection of each seven-plane DAPI z-stack. Set `context: false` to use masked crops in which signal outside the target nucleus has been removed. The source provides both masked and contextual crops. BenchRep includes only nuclei for which both are available. The sample contains no separate mask.

- The study used cell-type markers and tissue location to identify cells. BenchRep maps the source annotations to **eight cell types** across three tissue specimens.
- `metadata` includes the tissue ID, cell type and the original tissue-specific annotation (`fine_label`).
- There is **no predefined split**. Use tissue filters to hold out samples.
- BenchRep downloads the full **2.9 GiB** archive and extracts only selected nuclei and the requested view.

[BBBC051](https://bbbc.broadinstitute.org/BBBC051) · [Woloshuk et al. (2020)](https://doi.org/10.1002/cyto.a.24274) · [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)

#### OpenCell · Protein localization in live HEK293T cells

Set `dataset.name: opencell` to assess whether embeddings group **different proteins with similar subcellular localization**. Each field shows a cell line expressing one endogenously tagged protein. The default channels, `[DNA, protein]`, show Hoechst-stained nuclei and the tagged protein in a 2D maximum intensity projection.

- OpenCell researchers manually annotated localizations for each protein. BenchRep retains 4,162 FOVs from 868 genes with **exactly one grade 3 (very prominent) localization**. A protein can still have weaker localizations. Of the 6,301 source fields, 2,112 have multiple grade 3 annotations and 27 have none.
- Each FOV inherits its protein's label. `metadata` includes `gene`, `ensembl_id`, `fov_id` and `localization`. The 17 label IDs follow alphabetical order in `dataset.classes` and stay fixed across subsets.
- There is **no predefined split**. Use `filters.genes.exclude` during training and `filters.genes.include` during prediction to hold out proteins. The default `val_fraction` splits FOVs, so fields from the same gene can occur on both sides. For validation by gene, supply [separate datasets](datamodules.md#supply-your-own-partitions-or-loaders).
- For [predictability probes](../evaluation/predictability.md#estimate-performance-on-held-out-observations), use `stratified_group_kfold` with `group_key: gene`. Check how many distinct genes each class retains after filtering and sampling. For example, the full `cell_contact` class contains 24 FOVs from just 5 genes. A class with fewer genes than folds will be absent from at least one test fold.
- BenchRep uses the [SubCell evaluation metadata](https://github.com/czi-ai/subcell-evaluation-data) (21.5 MiB) to identify each FOV once across all its cell crops. It downloads the **original OpenCell projections** for the selected fields (1.37 MiB each, about 5.6 GiB for all eligible fields). Each TIFF contains both channels.

!!! note "Gene identifiers"
    The [SubCell metadata preparation](https://github.com/czi-ai/subcell-evaluation-data/tree/main/metadata) matches annotations to images by gene symbol. For 25 of the 868 eligible genes, the Ensembl ID in the image filename differs from the ID in the localization annotation table. BenchRep reports the image's Ensembl ID. Check the mapping before joining external annotations.

[OpenCell](https://opencell.sf.czbiohub.org/download) · [Cho et al. (2022)](https://doi.org/10.1126/science.abi6983) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)

## Select a dataset

The `dataset` section selects a registered implementation and supplies its constructor parameters:

```yaml
dataset:
  name: mnist
  params:
    root: data/mnist
    split: train
    download: true
```

Here, `split: train` selects the dataset's own training set. Reserving part of that set for validation is a separate [datamodule operation](datamodules.md#dataset-splits-and-validation-subsets).

Built-in datasets have dedicated [configuration schemas](../../reference/schemas/shared.md#datasets). Externally registered datasets use [`CustomDatasetConfig`][benchrep.assembly.schemas.training_config_schema.CustomDatasetConfig], whose `params` mapping is passed to the registered constructor or factory, which must return a [`BaseDataset`][benchrep.architecture.data.datasets.BaseDataset] instance. The config shape remains `name` plus `params`.

See the [dataset catalogue](../../reference/components/datasets.md) for built-ins and [Registering components](../extensibility/registration.md) for external datasets. [`inspect_registry("dataset")`][benchrep.inspect_registry] lists available registrations.

## A sample becomes a batch

A canonical image sample might contain:

```python
sample = {
    "x": image_tensor,
    "label": 7,
    "sample_id": "sample-0042",
    "metadata": {"patient": "patient-A"},
}
```

The dataset returns an individual sample, without a batch dimension. PyTorch’s default dataloader collation combines samples field by field: image tensors are stacked into a batch of shape `(B, C, H, W)`, numeric labels become a tensor, and strings become a list. Dictionary keys are preserved, and nested dictionaries follow the same rules. For details, see PyTorch’s [default collation documentation](https://docs.pytorch.org/docs/stable/data.html#torch.utils.data.default_collate).

Samples therefore need compatible fields and values for batching. Variable image sizes, missing fields, or arbitrary Python objects may require preprocessing or a custom collation function. A valid sample dictionary alone does not guarantee a valid batch.

## Fields have different roles

| Consumer                  | Required input | Annotations and other fields |
|---------------------------| --- | --- |
| Built-in canonical AE/VAE | A tensor under `x`, used as the input and reconstruction target | `label`, `sample_id`, and a `metadata` mapping are supported by the standard prediction contract; custom objectives can access additional batch fields |
| External canonical AE/VAE<sup>1</sup> | Standard dictionary batch containing `x` with BenchRep-managed data; may use a custom batch format when also overriding the datamodule | Prediction outputs must still satisfy the canonical family’s output and annotation contract |
| Composite model           | Tensor fields named under `composite_model_declarations.expects` |Optional `batch_metadata` declarations identify observation annotations for prediction. Any fields declared there must be present in each batch. |
| YOYO model                | Fields expected by the supplied implementation | No declared roles; prediction exports inspect explicitly selected outputs |

*<sup>1</sup> "External" refers to models supplied through [whole-model runtime overrides](../extensibility/runtime-implementations.md#supply-a-model).*


For composite models, distinguish values used for computation from annotations. For example, a class label used by a classification loss must be declared under `expects` with the appropriate target role and connected to that loss. A patient identifier retained for grouping or annotating predictions belongs under `batch_metadata`. See [Composite models](../models/composite.md) and [Losses and objectives](../models/losses.md).

!!! info "Roles also guide behavior"
    Roles describe what a field represents, but can also affect validation, defaults, and exports. Some distinctions are descriptive for a particular operation; others change its behavior. For example, a unique `sample_image` input becomes the default transform input, while metadata with the `index` role supplies the AnnData observation index. See [Composite models](../models/composite.md) for the individual roles and their effects.

The model receives samples **after transformation**. Your dataset therefore does not need to supply fields that a transform pipeline creates, such as a second augmented image derived from the original. By the time samples reach the model, however, all fields declared under `expects` and `batch_metadata` must be present.

Prediction exports contain the fields supported by the model's prediction interface. For example, canonical models support `label`, `sample_id`, and `metadata` annotations. Adding another field to your dataset does not automatically include it in the exported AnnData; see [Selecting prediction exports](../prediction/exports.md).

!!! warning "Sample identity"
    The torchvision adapters number samples within each split. For example, MNIST's training and test sets both contain a sample with `sample_id=0`, but these are different images. When combining outputs, keep track of which dataset and split they came from.

    BBBC010 uses the well ID for images and the full worm ID for crops. BBBC037 identifies an FOV by plate, well, and site. BBBC048 uses the source cell ID. BBBC051 combines the tissue ID and source filename stem. OpenCell uses the original FOV ID (`fov_id`). These IDs stay fixed when you select a subset. For your own dataset, you can use identifiers such as filenames or cell IDs.

## Where validation happens

[`BaseDataset`][benchrep.architecture.data.datasets.BaseDataset] defines [`__len__()`][benchrep.architecture.data.datasets.BaseDataset.__len__] and [`__getitem__()`][benchrep.architecture.data.datasets.BaseDataset.__getitem__]; its [`validate_sample()`][benchrep.architecture.data.datasets.BaseDataset.validate_sample] helper checks that a sample is a dictionary. More specific checks belong to the consumers: routed transforms require tensor inputs and outputs, built-in canonical models require tensor-valued `x`, and composite execution checks declared fields and component tensor contracts.

Configuration validation cannot inspect every real sample. A schema-valid dataset configuration can still fail when data is read, collated, or passed to a model. The [extension reference](../../reference/interfaces.md#datasets-and-transforms) documents the dataset interface; [Architecture component contracts](../models/component-contracts.md) explains model-side expectations.
