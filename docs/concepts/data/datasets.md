# Datasets and sample structure

BenchRep datasets follow the PyTorch `Dataset` interface. [`__len__()`][benchrep.architecture.data.datasets.BaseDataset.__len__] returns the number of samples, and [`__getitem__()`][benchrep.architecture.data.datasets.BaseDataset.__getitem__] returns one sample as a dictionary. The [model family](../workflows/workflows.md#model-families) determines which fields are required and how the model uses them.

To use your own data through configuration, implement or adapt your dataset as a [`BaseDataset`][benchrep.architecture.data.datasets.BaseDataset] subclass, register it, and select its name in your config. The built-in datasets use the same mechanism. See [Register external components](../../guides/register-components.md#adapt-an-external-dataset) for an example.

## Built-in datasets

BenchRep includes toy datasets from torchvision for prototyping workflows and biological images from the [Broad Bioimage Benchmark Collection (BBBC)](https://bbbc.broadinstitute.org/) and [OpenCell](https://opencell.sf.czbiohub.org/) for benchmarking microscopy representations.

Every built-in dataset returns an image tensor (`x`), an integer `label`, and a `sample_id`. The biological datasets also return a `metadata` dictionary. Select a dataset name to see its class reference.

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

*<sup>1</sup> The term "pathway" follows the terminology of the original dataset and encompasses signaling pathways (e.g. MAPK), cellular processes (e.g. autophagy), metabolic processes (e.g. oxidative phosphorylation), stress responses (e.g. ER stress), and functional protein classes (e.g. transcription factors).*

Shapes are channels × height × width with default settings, before [transforms](transforms.md). Counts cover all available splits. For BBBC037, counts reflect the default selection of fields with pathway annotations. For BBBC051, each nucleus is counted once, provided both masked and contextual crops are available. OpenCell counts include fields with one grade 3 localization. Download sizes below exclude extracted files.

**Choose a split that matches your question.** The toy datasets and BBBC048 provide predefined training and test splits, selectable through `dataset.params.split`. For the remaining [biological datasets](#biological-datasets), use dataset-specific filters to define your own splits. For example, to assess generalization to unseen wells, specimens, or genes, exclude entire groups during training and select them during prediction.

Reserving a subset of the training data for validation is a separate [datamodule operation](datamodules.md#dataset-splits-and-validation-subsets).

!!! note "Unlabeled samples"
    STL-10 and BBBC037 use `label=-1` for samples without a class annotation. When you use `label` as the target or reference, classification probes and external clustering metrics treat `-1` as a class. Exclude these samples if you want to score only the annotated classes.

### Toy datasets

The torchvision adapters return `uint8` images. Use a transform pipeline for conversion to floating point, scaling, and normalization. The first download includes all splits.

- **[MNIST](https://keras.io/api/datasets/mnist/)** (11 MiB) has 60,000 training and 10,000 test images. [LeCun et al. (1998)](https://doi.org/10.1109/5.726791) · [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)
- **[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html)** (163 MiB) has 50,000 training and 10,000 test images. [Krizhevsky (2009)](https://www.cs.toronto.edu/~kriz/learning-features-2009-TR.pdf)
- **[STL-10](https://cs.stanford.edu/~acoates/stl10/)** (2.46 GiB) has 5,000 training and 8,000 test images, plus 100,000 unlabeled images for representation learning. The `unlabeled` split uses `label=-1`. The `train+unlabeled` split combines these images with the training set. [Coates et al. (2011)](https://proceedings.mlr.press/v15/coates11a.html)

For CIFAR-10 and STL-10, consult the linked dataset sources for usage and attribution terms.

### Biological datasets

#### BBBC010 · *C. elegans* live/dead assay

Compare whole wells or individual worms after exposure to *Enterococcus faecalis*. The default `sample_level: image` returns one brightfield image per well. Set `sample_level: worm` for masked single-worm crops. To include the fluorescence readout used in the original survival assay, set `channels: [brightfield, sytox]`.

- BenchRep assigns **well-level labels** from the control layout. The 52 ampicillin-treated wells (columns 1–12) are labeled `mostly_live` (1) and the 48 untreated wells (columns 13–24) are labeled `mostly_dead` (0).
- `metadata` includes `well`, `treatment`, and `well_label`. Each crop also carries its source `worm_id`.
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
- `metadata` includes the plate, well, well ID, site, well role, gene, construct, Broad sample ID, and pathway.
- There is **no predefined split**. Depending on the benchmarking objective, you could, for example, hold out plates to assess generalization across experimental replicates or genes to assess generalization to unseen perturbations.
- BenchRep downloads only the selected fields and channels. The default selection requires about **101 GiB**.

[BBBC037](https://bbbc.broadinstitute.org/BBBC037) · [Rohban et al. (2017)](https://doi.org/10.7554/eLife.24060) · [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)

#### BBBC048 · Cell cycle in Jurkat cells

Use brightfield and darkfield images from imaging flow cytometry to assess how well a representation captures **cell-cycle progression**.

- The researchers assigned **cell-cycle labels** using propidium iodide (PI) to measure DNA content and MPM2 staining to identify mitotic cells. For label-free prediction, keep the default channels. Adding `PI` gives the model access to a signal used to establish ground truth. MPM2 is not available.
- `metadata` retains the original `phase` and the `class_name` for the chosen `label_mode`. The default `seven_class` preserves all phases. Use `five_class` to collapse G1, S, and G2 into Interphase or `four_class` to collapse the mitotic stages into Mitosis.
- The authors' [DeepFlow lists](https://github.com/theislab/deepflow/tree/bf8477c0b94477c5df394169e45242d1d524348d/records) define the **training and test splits**. Select `train` for 29,039 cells or `test` for 3,227. The default `all` includes both. BenchRep counts each ID once, even when the training list repeats it.
- BenchRep downloads the [authors' copy of `CellCycle.zip`](https://github.com/theislab/deepflow#access-the-data) (about **172 MiB**), plus the requested split list, if any. It extracts only selected cells and channels.

!!! note "Rare phases and duplicate images"
    Only 15 cells are in anaphase, including two in the test split. Check phase counts before subsetting or running cross-validation.

    G1 cells `1336` and `1337` have byte-identical images. BenchRep retains both source IDs. Both belong to the training split. If you reserve a validation subset, check that the two images stay together.

[BBBC048](https://bbbc.broadinstitute.org/BBBC048) · [Eulenberg et al. (2017)](https://doi.org/10.1038/s41467-017-00623-3) · [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/)

#### BBBC051 · Human kidney cortex nuclei

Test how well **nuclear morphology predicts cell type**. By default, BenchRep returns a maximum intensity projection of each seven-plane DAPI z-stack. Set `context: false` to use masked crops in which signal outside the target nucleus has been removed. The source provides both masked and contextual crops. BenchRep includes only nuclei for which both are available. The sample contains no separate mask.

- The study used cell-type markers and tissue location to identify cells. BenchRep maps the source annotations to **eight cell types** across three tissue specimens.
- `metadata` includes the tissue ID, cell type, and the original tissue-specific annotation (`fine_label`).
- There is **no predefined split**. Use tissue filters to hold out samples.
- BenchRep downloads the full **2.9 GiB** archive and extracts only selected nuclei and the requested view.

[BBBC051](https://bbbc.broadinstitute.org/BBBC051) · [Woloshuk et al. (2020)](https://doi.org/10.1002/cyto.a.24274) · [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)

#### OpenCell · Protein localization in live HEK293T cells

Set `dataset.name: opencell` to assess whether embeddings group **different proteins with similar subcellular localization**. Each field shows a cell line expressing one endogenously tagged protein. The default channels, `[DNA, protein]`, show Hoechst-stained nuclei and the tagged protein in a 2D maximum intensity projection.

- OpenCell researchers manually annotated localizations for each protein. BenchRep retains 4,162 FOVs from 868 genes with **exactly one grade 3 (very prominent) localization**. A protein can still have weaker localizations. Of the 6,301 source fields, 2,112 have multiple grade 3 annotations and 27 have none.
- Each FOV inherits its protein's label. `metadata` includes `gene`, `ensembl_id`, `fov_id`, and `localization`. The 17 label IDs follow alphabetical order in `dataset.classes` and stay fixed across subsets.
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

In the sample dictionary below, `x` is an image of a single cell, `label` encodes the cell type, and `patient` identifies the donor.

```python
sample = {
    "x": image_tensor,
    "label": 7,
    "sample_id": "sample-0042",
    "metadata": {"patient": "patient-A"},
}
```

<strong class="highlight">BenchRep reserves the optional `metadata` field for a flat mapping of annotations.</strong> Its keys must be strings distinct from all top-level keys. For example, `patient` can appear at the top level or inside `metadata`, but never in both places.

[Transform pipelines](transforms.md#route-fields-through-pipelines) operate on top-level fields before batching. A pipeline can create a field, such as a second augmented view of `x`, so the dataset itself can omit that field.

[PyTorch’s default collation](https://docs.pytorch.org/docs/stable/data.html#torch.utils.data.default_collate) preserves the dictionary structure. For a batch of `B` samples like the one above, it stacks the images into a tensor of shape `(B, C, H, W)` and combines the integer labels into a tensor of shape `(B,)`. The sample IDs and patient IDs become lists of strings under `batch["sample_id"]` and `batch["metadata"]["patient"]`, respectively.

Variable image sizes, missing fields, or arbitrary Python objects may require preprocessing or a custom collation function.

!!! warning "Sample identity"
    The torchvision adapters number samples within each split. For example, MNIST's training and test sets both contain a sample with `sample_id=0`, but these are different images. When combining outputs, keep track of which dataset and split they came from.

    BBBC010 uses the well ID for images and the full worm ID for crops. BBBC037 identifies an FOV by plate, well, and site. BBBC048 uses the source cell ID. BBBC051 combines the tissue ID and source filename stem. OpenCell uses the original FOV ID (`fov_id`). These IDs stay fixed when you select a subset. For your own dataset, you can use identifiers such as filenames or cell IDs.

## Fields have different roles

In Composite models, distinguish between `metadata`, an optional field in the sample dictionary, and `batch_metadata`, a configuration field that declares which annotations to retain during prediction. A field stored in `metadata` can be declared under either `expects` or `batch_metadata`, depending on its intended use.

| Model family | Fields used for computation | Prediction annotations |
| --- | --- | --- |
| [Built-in AE/VAE](../models/canonical.md) | `x` supplies both the input image and the reconstruction target. | The model automatically forwards `sample_id`, `label`, and `metadata` when present. |
| [External AE/VAE](../extensibility/runtime-implementations.md#supply-a-model) | BenchRep-managed data must supply `x`. If you also supply your own datamodule, you can use a custom batch format. | Prediction outputs must still follow the canonical family’s annotation contract. |
| [Composite](../models/composite.md#how-composite-reads-a-batch) | `expects` declares tensors available to components and ordinary losses. Non-image inputs may also come from `metadata`. | `batch_metadata` selects identifiers and annotations from top-level fields or `metadata`. Declared scalar inputs are also exported. |
| [YOYO](../models/yoyo.md#choose-the-data-interface) | The supplied model determines how to read the batch. | The model chooses which annotations to return from `predict_step()`. |

[Custom objectives](../models/losses.md#custom-objectives) in the canonical and Composite families receive the complete batch, including nested metadata and any additional fields.

### Declaring sample fields in Composite

To classify cells by type and retain patient IDs for evaluation, you can use the [sample above](#a-sample-becomes-a-batch) unchanged. In the training config, declare the relevant fields by name.

```yaml
composite_model_declarations:
  expects:
    x: sample_image
    label: categorical_prediction_target_scalar
  batch_metadata:
    sample_id: index
    patient: group
```

[Composite](../models/composite.md#how-composite-reads-a-batch) finds `label` at the top level and `patient` inside `metadata`. The [classification loss](../models/losses.md#wire-composite-losses) can use `expects.label`. On [AnnData export](../prediction/exports.md#observation-annotations), `sample_id` supplies the observation index and `patient` becomes `adata.obs["patient"]`.

Assigning the `group` role to a field does not automatically group samples into folds. For instance, to evaluate a probe on held-out BBBC037 plates, declare `plate: group` under `batch_metadata` in training, then set `group_key: plate` when configuring [grouped cross-validation](../evaluation/predictability.md#estimate-performance-on-held-out-observations) in evaluation.

## Where validation happens

When implementing a [custom dataset](../../reference/interfaces.md#datasets-and-transforms), call [`self.validate_sample(sample)`][benchrep.architecture.data.datasets.BaseDataset.validate_sample] in `__getitem__()` before returning the sample. The helper checks that the sample is a dictionary and validates the structure and keys of `metadata`, if present. Inheriting from `BaseDataset` alone does not run this check.

When transforms are enabled, `BenchRepDataModule` wraps the dataset in `TransformedDataset`, which automatically calls `validate_sample()` before and after applying the pipelines. This catches cases where a pipeline creates a top-level field whose name already exists in `metadata`.

Composite also checks the collated batch, including batches supplied by an external datamodule. It validates `metadata`, looks up the declared fields, and checks that input tensors have the [structure required by their roles](../models/component-contracts.md#supported-tensor-structures). During prediction, each `batch_metadata` field must supply one value per sample. Tensor annotations must have shape `(B,)` or `(B, 1)`.
