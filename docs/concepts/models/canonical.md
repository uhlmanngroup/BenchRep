# Canonical families

The canonical autoencoder and VAE families provide predefined model implementations. You configure compatible encoders and decoders, choose losses, and let BenchRep connect them.

Both built-in models use `batch["x"]` as the encoder input and reconstruction target. During prediction, they automatically forward `sample_id`, `label`, and `metadata` when present. For example, with [AnnData export](../prediction/exports.md#observation-annotations) enabled, `batch["metadata"]["patient"]` becomes `adata.obs["patient"]`. An extra top-level field such as `batch["patient"]` is not forwarded automatically.

BenchRep passes [predefined tensor arguments](losses.md#canonical-models-supply-loss-inputs) to reconstruction and regularization losses. To use annotations during training, write a [custom objective](losses.md#custom-objectives) that reads them directly from the batch.

You can also supply a complete canonical model through a runtime override. Its required batch format depends on whether you also replace the datamodule, while the family's prediction contract applies in both cases. See the [contract comparison](../extensibility/runtime-implementations.md#compatibility-checks-and-runtime-checks) and [runtime-override tutorial](../../guides/bring-your-own-model-or-datamodule.md#custom-canonical-autoencoder-and-datamodule). Use [YOYO](yoyo.md) when your implementation does not fit the canonical model or output interfaces.

## Autoencoder

[`Autoencoder`][benchrep.architecture.models.autoencoder.Autoencoder] encodes `x` into an embedding, then decodes that embedding into a reconstruction. Its [`forward()`][benchrep.architecture.models.autoencoder.Autoencoder.forward] returns both under `embedding` and `reconstruction`.

The encoder's `output_dim` sets the embedding width. BenchRep supplies that width as the decoder's `input_dim` when omitted and supported by the decoder constructor; an explicit value must agree. The decoder's output shape must also be compatible with the input image shape.

Use this family when the encoder–decoder arrangement already fits your problem, for example to compare MLP and convolutional encoders or different reconstruction losses. The built-in autoencoder accepts **only reconstruction losses and custom objectives**, and at least one must be configured.

## Variational autoencoder

[`VAE`][benchrep.architecture.models.vae.VAE] inserts a [`GaussianVariationalHead`][benchrep.architecture.heads.variational.GaussianVariationalHead] between the encoder and decoder. For each input, the head predicts the mean (`z_mu`) and log-variance (`z_logvar`) of a diagonal Gaussian distribution over latent values. This distribution is the model's approximate posterior. During training and validation, the decoder reconstructs the image from a latent vector sampled from that distribution.

The following training-config fragment defines an MNIST-sized model:

```yaml
model:
  name: vae
  params:
    latent_dim: 32
encoder:
  name: mlp
  params:
    input_shape: [1, 28, 28]
    output_dim: 128
    hidden_dims: [256]
decoder:
  name: mlp
  params:
    output_shape: [1, 28, 28]
    hidden_dims: [256]
    output_activation: sigmoid
```

Here, `128` is the encoder's **feature width**, while `32` is the **latent dimension**. BenchRep constructs the variational head with those dimensions and supplies `32` to the decoder. Unlike the autoencoder, the VAE's encoder output is not itself the final representation.

??? note "Encoder-to-latent compression"
    When building a VAE from configuration, BenchRep logs a warning if the encoder's output width is at least 8 times the latent dimension. This flags a potentially restrictive bottleneck; it does not make the configuration invalid.

The usual VAE objective combines reconstruction with Gaussian KL divergence, which penalizes departures of the approximate posterior from a standard normal prior. BenchRep requires both reconstruction and regularization roles unless a custom objective is supplied; a custom objective may complement or replace them. Selecting `vae` determines the architecture, but does not add omitted objective terms for you. See [Loss requirements](losses.md#which-losses-can-a-family-use).

### Forward values and prediction

[`VAE.forward()`][benchrep.architecture.models.vae.VAE.forward] returns:

| Key | Value |
| --- | --- |
| `embedding` | Posterior mean; the same tensor as `z_mu` |
| `z_mu` | Mean of each latent Gaussian dimension |
| `z_logvar` | Log-variance of each latent Gaussian dimension |
| `z_sample` | A sampled latent vector |
| `reconstruction` | Decoder output from the selected latent source |

??? note "Why both `embedding` and `z_mu`?"
    `embedding` provides a common representation field across canonical models, while `z_mu` explicitly identifies the VAE’s posterior mean. Both refer to the same tensor.

In the example above, the latent tensors each have shape `(B, 32)`, while the encoder features have shape `(B, 128)`. [`VAE.encode()`][benchrep.architecture.models.vae.VAE.encode] returns those encoder features, whereas [`Autoencoder.encode()`][benchrep.architecture.models.autoencoder.Autoencoder.encode] returns the embedding directly.

Training and validation use sampled reconstructions. Prediction defaults to decoding the mean for internally built VAEs. To decode samples instead, set this in the prediction config:

```yaml
inference:
  canonical_vae_reconstruction_latent_source: sample
```

This changes the reconstruction source, not the meaning of `embedding`. The head still draws and returns `z_sample` when reconstruction uses the mean.

For direct Python use, `forward(x, reconstruction_latent_source="mean")` selects mean-based reconstruction explicitly. Calling `eval()` alone does not change the default forward behavior: the head continues sampling, and the decoder receives the sample unless instructed otherwise.

## What can be changed?

Registered encoders and decoders can have different internal architectures, provided they implement the [canonical component interfaces](component-contracts.md#canonical-models-predefined-interfaces-and-dimensions). Loss registries can also be extended. A [custom objective](losses.md#custom-objectives) can use additional batch fields, such as labels, and may contain learnable modules of its own.

The standard canonical configuration does not, however, declare multiple model inputs, add arbitrary heads, rewire the forward graph, or select a separate reconstruction target. Nor does placing labels in a batch create a supervised objective. Use [composite assembly](composite.md) when you want these relationships expressed in configuration.

For behavior implemented directly in Python, canonical entrypoints accept a model class or instance through [runtime overrides](../workflows/overrides.md#supply-an-implementation). You can subclass the concrete [`Autoencoder`][benchrep.architecture.models.autoencoder.Autoencoder] or [`VAE`][benchrep.architecture.models.vae.VAE] to reuse their behavior. Their abstract base classes, [`BenchRepAutoencoderModel`][benchrep.interfaces.models.BenchRepAutoencoderModel] and [`BenchRepVAEModel`][benchrep.interfaces.models.BenchRepVAEModel], define the corresponding workflow contracts without implementing the model computation. Inherit directly from the matching base when you want to provide the computation and required Lightning hooks yourself. Your implementation must satisfy the family's prediction contract. Replacing the model bypasses the ordinary model, objective, and optimizer construction settings.

## Implementation

The concrete [`Autoencoder`][benchrep.architecture.models.autoencoder.Autoencoder] and [`VAE`][benchrep.architecture.models.vae.VAE] classes inherit their corresponding BenchRep model bases, which are Lightning modules. The bases establish the workflow integration contract; the concrete classes implement the actual computation. They do **not** use composite assembly internally. See [Why separate model families?](../workflows/workflows.md#why-separate-model-families) for the rationale of this design choice.

### Construction and module ownership

`build_model()` reads the training configuration carried by the resolved training or prediction run specification. It looks up the configured model in `MODELS` and, for the canonical classes, dispatches to `build_autoencoder()` or `build_vae()`. These functions live in the [model builder](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/assembly/builders/model_builder.py).

Both builders use `build_encoder()` and `build_decoder()` to construct an encoder and a compatible decoder. For an autoencoder, the decoder receives `encoder.output_dim` as its input width; for a VAE, it receives the configured `latent_dim`. Where supported, the decoder builder also infers its initial feature-map shape from `encoder.feature_shape`. These dimension-handling rules are implemented in the [architecture builder](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/assembly/builders/architecture_builder.py).

`build_vae()` additionally constructs a [`GaussianVariationalHead`][benchrep.architecture.heads.variational.GaussianVariationalHead] with `in_features=encoder.output_dim` and the configured `latent_dim`. Each builder then passes the instantiated components to the corresponding [`Autoencoder`][benchrep.architecture.models.autoencoder.Autoencoder] or [`VAE`][benchrep.architecture.models.vae.VAE] constructor.

The constructor also receives loss terms and optimizer/scheduler factories:

- `build_loss_terms()` constructs the loss terms passed to the model; see [Loss implementation](losses.md#implementation) for their construction and organization.
- `build_optimizer_factory()` and, when configured, `build_lr_scheduler_factory()` return callables that retain the selected constructors and settings. The model invokes them later from `configure_optimizers()`.

See the [loss builder](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/assembly/builders/loss_builder.py) and [optimizer builder](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/assembly/builders/optimizer_builder.py) for these helper implementations.

The model stores its components as `self.encoder`, `self.decoder`, and, for VAE, `self.variational_head`. Configured loss groups are stored in `ModuleDict` attributes such as `self.reconstruction_losses`. PyTorch therefore includes these submodules in parameter discovery, device movement, and checkpoint state, including trainable parameters inside custom losses.

### Forward computation

[`Autoencoder.forward()`][benchrep.architecture.models.autoencoder.Autoencoder.forward] and [`VAE.forward()`][benchrep.architecture.models.vae.VAE.forward] implement conventional AE/VAE forward passes using `self.encode()` and `self.decode()`, with the VAE additionally passing encoder features through `self.variational_head()`.

Inside [`GaussianVariationalHead.forward()`][benchrep.architecture.heads.variational.GaussianVariationalHead.forward], two learned linear layers produce `z_mu` and `z_logvar`. Its [`reparameterize()`][benchrep.architecture.heads.variational.GaussianVariationalHead.reparameterize] method computes `z_sample = z_mu + exp(0.5 * z_logvar) * noise`, with standard-normal noise.

See [autoencoder.py](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/architecture/models/autoencoder.py), [vae.py](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/architecture/models/vae.py), and [variational.py](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/architecture/heads/variational.py) for the forward implementations.

### Training, validation, and prediction hooks

Each model class implements its own `_compute_loss_step()`, which its training and validation hooks call with different stage labels. It supplies the canonical loss inputs and returns the weighted scalar objective.

| Hook | What the concrete model does |
| --- | --- |
| `training_step()` ([AE][benchrep.architecture.models.autoencoder.Autoencoder.training_step] / [VAE][benchrep.architecture.models.vae.VAE.training_step]) | Calls `_compute_loss_step()` with `stage="train"`, returning the weighted training loss |
| `validation_step()` ([AE][benchrep.architecture.models.autoencoder.Autoencoder.validation_step] / [VAE][benchrep.architecture.models.vae.VAE.validation_step]) | Calls `_compute_loss_step()` with `stage="val"`, using validation metric names |
| `configure_optimizers()` ([AE][benchrep.architecture.models.autoencoder.Autoencoder.configure_optimizers] / [VAE][benchrep.architecture.models.vae.VAE.configure_optimizers]) | Calls the optimizer factory with `self.parameters()` and optionally constructs its learning-rate scheduler |
| `predict_step()` ([AE][benchrep.architecture.models.autoencoder.Autoencoder.predict_step] / [VAE][benchrep.architecture.models.vae.VAE.predict_step]) | Calls the forward computation and packages outputs with the input image and supported annotations |
| `test_step()` ([AE][benchrep.architecture.models.autoencoder.Autoencoder.test_step] / [VAE][benchrep.architecture.models.vae.VAE.test_step]) | Calls `_compute_loss_step()` with `stage="test"`; **not invoked by BenchRep workflows** |

Lightning handles backward passes and optimizer updates from the returned training loss. The model supplies the objective; it does not manually run a separate optimizer for each loss. See [Loss implementation](losses.md#implementation) for weighting and aggregation, and [Training and optimization](../training/optimization.md) for execution controls.

Prediction bypasses `_compute_loss_step()` and does not calculate training losses. Instead, `predict_step()` returns [`AutoencoderPredictionOutput`][benchrep.interfaces.contracts.AutoencoderPredictionOutput] or [`VAEPredictionOutput`][benchrep.interfaces.contracts.VAEPredictionOutput], rather than the forward dictionary itself. This is where `sample_id`, `label`, and `metadata` are carried from the batch into the export interface.

The [model implementation reference](../../reference/components/models.md) links each constructor and method to its source. A subclass can reuse these computations; an implementation derived directly from the [model base interfaces](../../reference/interfaces.md#whole-model-overrides) must supply the hooks required by its workflow and satisfy the family's prediction contract.