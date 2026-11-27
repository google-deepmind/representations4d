# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Readout heads and wrappers for 4D representations."""

import dataclasses
import functools
from typing import Any, Optional

import einops
from flax import linen as nn
import jax
import jax.numpy as jnp
from kauldron import kd
from kauldron import kontext
from kauldron import typing as kd_typing
from kauldron.contrib.modules import readout as kd_readout

from representations4d.models.forecasting import diffusion_backbone as forecasting_backbone
from representations4d.models.forecasting import readout as forecasting_readout

Float = kd_typing.Float
typechecked = kd_typing.typechecked
HackableDiffusionReadoutWrapper = (
    forecasting_readout.HackableDiffusionReadoutWrapper
)
IdentityEmbedder = forecasting_backbone.IdentityEmbedder


class MLP(nn.Module):
  """A simple MLP."""

  hidden_size: int
  output_size: Optional[int] = None
  num_hidden_layers: int = 1

  @typechecked
  @nn.compact
  def __call__(self, inputs: Float['*B c']) -> Float['*B d']:
    output_size = self.output_size or inputs.shape[-1]
    x = inputs
    for _ in range(self.num_hidden_layers):
      x = nn.Dense(self.hidden_size, dtype=x.dtype)(x)
      x = nn.gelu(x)
    x = nn.Dense(output_size, dtype=x.dtype)(x)
    return x


class AttentionReadout(nn.Module):
  """Cross-attention readout with learnable latent queries."""

  num_classes: int
  num_params: int
  num_heads: int
  num_queries: int = 1
  match_vjepa_implementation: bool = True
  add_temporal_posenc: bool = True
  num_test_clips: int = 1
  is_training = kd.nn.train_property()
  dropout_rate: float = 0.0
  output_shape: Optional[tuple[int, ...]] = None
  decoding_patch_size: Optional[tuple[int, ...]] = None

  def __post_init__(self):
    if (self.output_shape is None and self.decoding_patch_size is not None) or (
        self.output_shape is not None and self.decoding_patch_size is None
    ):
      raise ValueError(
          'Both output_shape and decoding_patch_size must be specified or None.'
      )
    super().__post_init__()

  @nn.compact
  @typechecked
  def __call__(
      self, inputs: Float['B T N C'], queries: Optional[Float['B Q D']] = None
  ):
    num_params_per_head = self.num_params // self.num_heads
    if num_params_per_head * self.num_heads != self.num_params:
      raise ValueError(
          f'num_params ({self.num_params}) must be a multiple of num_heads'
          f' ({self.num_heads}).'
      )
    feats = inputs
    if self.match_vjepa_implementation:
      feats = nn.LayerNorm(dtype=feats.dtype)(feats)
      use_bias = True
    else:
      use_bias = False

    if self.add_temporal_posenc:
      posenc = kd.nn.LearnedEmbedding(name='temporal_posenc')(
          feats.shape, axis=-3
      )
      posenc = posenc.astype(feats.dtype)
      feats += posenc
    feats = einops.rearrange(feats, '... T N C -> ... (T N) C')

    if queries is None:
      num_queries = self.num_queries
      query = self.param(
          'query',
          nn.initializers.normal(stddev=0.02),
          [num_queries, self.num_heads, num_params_per_head],
          feats.dtype,
      )
      query = jnp.broadcast_to(query, (feats.shape[0],) + query.shape)
    else:
      num_queries = queries.shape[-2]
      query = nn.Dense(self.num_heads * num_params_per_head, dtype=feats.dtype)(
          queries
      )
      query = einops.rearrange(
          query, '... Q (h n) -> ... Q h n', h=self.num_heads
      )

    key_val_dense = functools.partial(
        nn.DenseGeneral,
        features=(self.num_heads, num_params_per_head),
        axis=-1,
        dtype=feats.dtype,
        use_bias=use_bias,
    )
    key = key_val_dense(name='key_embedding')(feats)
    value = key_val_dense(name='value_embedding')(feats)

    token = nn.dot_product_attention(
        query=query,
        key=key,
        value=value,
    )
    token = nn.Dropout(rate=self.dropout_rate)(
        token, deterministic=not self.is_training
    )
    token = einops.rearrange(token, '... Q N c -> ... Q (N c)')

    if self.match_vjepa_implementation:
      query = einops.rearrange(query, '... Q N c -> ... Q (N c)')
      token = query + nn.Dense(self.num_params, dtype=token.dtype)(token)
      residual = token
      token = nn.LayerNorm(dtype=token.dtype)(token)
      token = MLP(
          hidden_size=self.num_params * 4,
          num_hidden_layers=1,
      )(token)
      token = token + residual

    if num_queries == 1:
      token = jnp.squeeze(token, axis=-2)

    out = nn.Dense(self.num_classes, dtype=token.dtype)(token)
    if self.output_shape is not None and self.decoding_patch_size is not None:
      channel_dim = self.output_shape[-1] if len(self.output_shape) == 4 else 1
      out = einops.rearrange(
          out,
          'B (n_pixels_patch0 n_pixels_patch1 n_pixels_patch2) (patch_size0'
          ' patch_size1 patch_size2 c) -> B (n_pixels_patch0 patch_size0)'
          ' (n_pixels_patch1 patch_size1) (n_pixels_patch2 patch_size2) c',
          patch_size0=self.decoding_patch_size[0],
          patch_size1=self.decoding_patch_size[1],
          patch_size2=self.decoding_patch_size[2],
          n_pixels_patch0=self.output_shape[0] // self.decoding_patch_size[0],
          n_pixels_patch1=self.output_shape[1] // self.decoding_patch_size[1],
          n_pixels_patch2=self.output_shape[2] // self.decoding_patch_size[2],
          c=channel_dim,
      )

    if self.num_test_clips > 1 and not self.is_training:
      out = nn.softmax(out, axis=-1)
      out = einops.reduce(
          out,
          '(b n) ...-> b ...',
          'mean',
          n=self.num_test_clips,
      )
    return out


class AttentionReadoutDictWrapper(AttentionReadout):
  """Wrapper that returns a dict. Needed for DiffusionGenerativeReadout."""

  @nn.compact
  @typechecked
  def __call__(
      self, inputs: Float['B T N C'], queries: Optional[Float['B Q D']] = None
  ):
    out = super().__call__(inputs, queries)
    return {'values': out}


class NvidiaSchedule:
  """Variance Exploding schedule matching NvidiaVariant."""

  def alpha(self, time: jax.Array) -> jax.Array:
    return jnp.ones_like(time)

  def sigma(self, time: jax.Array) -> jax.Array:
    return time

  def logsnr(self, time: jax.Array) -> jax.Array:
    return -2.0 * jnp.log(time)

  def inverse_logsnr(self, logsnr: jax.Array) -> jax.Array:
    return jnp.exp(-0.5 * logsnr)

  def f(self, time: jax.Array) -> jax.Array:
    return jnp.zeros_like(time)

  def g(self, time: jax.Array) -> jax.Array:
    return jnp.sqrt(2.0 * time)

  def evaluate(self, time: jax.Array) -> dict[str, jax.Array]:
    return {
        'time': time,
        'alpha': self.alpha(time),
        'sigma': self.sigma(time),
        'logsnr': self.logsnr(time),
    }


class NvidiaTimeSamplerHD:
  """Log-Normal time sampler matching NvidiaTimeSampler."""

  def __init__(self, axes=(0,), pmean=-1.2, pstd=1.2):
    self.axes = axes
    self.pmean = pmean
    self.pstd = pstd

  def __call__(self, key: jax.Array, data_spec: jax.Array) -> jax.Array:
    ndim = data_spec.ndim
    normalized_axes = {ax if ax >= 0 else ax + ndim for ax in self.axes}
    shape = tuple(
        data_spec.shape[i] if i in normalized_axes else 1 for i in range(ndim)
    )
    return jnp.exp(self.pmean + self.pstd * jax.random.normal(key, shape=shape))


@dataclasses.dataclass(kw_only=True)
class ReadoutWrapperWithContext(kd_readout.ReadoutWrapper, kw_only=True):
  """An extension of ReadoutWrapper that adds context frames.

  They are concatenated to the batch as frames, context_frames.

  Attributes:
    model: The model onto which the readout head should be attached.
    model_inputs: Optional dictionary of model input key paths. Used to fill the
      keyword arguments for the `model.__call__` function from the context. For
      example, if the model expects two inputs `images` and `masks` then
      `model_inputs={"images": "batch.images", "masks": "batch.masks"}` would
      ensure that `batch["images"]` and `batch["masks"]` are fed as inputs. If
      set to None then the model inputs are filled using the `kontext.Key`
      annotations of the model.
    readout_heads: Dict of arbitrary nn.Modules to be used as trainable readout
      heads.
    readout_inputs: Dict of optional dictionaries of input key paths for the
      readout head. Similar to `model_inputs`, but in addition to "batch" also
      has access to the model predictions under "preds.model" and the model
      intermediates in "interms.model". If set to None then the readout inputs
      are filled using the `kontext.Key` annotations of the readout head.
    finetune: Whether to finetune the model. Defaults to False in which case
      there is a stop_gradient between the model and the readout head.
    context_frames: Number of context frames to concatenate to the batch.
  """

  model: nn.Module
  model_inputs: Optional[dict[str, str | None]] = None

  readout_heads: dict[str, nn.Module]
  readout_inputs: dict[str, dict[str, str | None] | None]

  finetune: bool = False

  context_frames: int = 1

  @typechecked
  @nn.compact
  def __call__(self, **kwargs) -> Any:
    model_inputs = self._get_model_inputs(kwargs)
    model_inputs = self._get_model_inputs_context(model_inputs)

    model_preds = self.model(**model_inputs)

    if not isinstance(model_preds, dict):
      raise ValueError(
          'The provided model must return a dict of predictions to be'
          ' compatible with ReadoutWrapperWithContext.'
      )

    if 'readouts' in model_preds:
      raise ValueError(
          'Key `readouts` found in model predictions. This key is reserved for'
          ' readout heads when using ReadoutWrapperWithContext.'
      )

    readouts = {}
    for head in self.readout_heads:
      readout_inputs = self._get_readout_inputs(kwargs, model_preds, head)
      if not self.finetune:
        readout_inputs = jax.lax.stop_gradient(readout_inputs)
      readout = self.readout_heads[head](**readout_inputs)
      readouts[head] = readout

    return model_preds | {'readouts': readouts}

  def _get_model_inputs_context(self, kwargs):
    # concatenate context frames to the batch
    inputs = {}
    for k, v in kwargs.items():
      context = jnp.tile(
          v[..., 0 : self.context_frames, :, :, :],
          [1, v.shape[1] // self.context_frames, 1, 1, 1],
      )
      input_with_context = jnp.concatenate(
          [v, context],
          axis=0,
      )
      inputs[k] = input_with_context
    return inputs

  def _get_readout_inputs(self, kwargs, preds, head):
    readout_batch_inputs = {
        k.removeprefix(f'readout_{head}_'): v
        for k, v in kwargs.items()
        if k.startswith(f'readout_{head}_')
    }
    readout_other_keypaths: Any = {
        k: v
        for k, v in self._get_readout_keypaths(head).items()
        if v is not None and not self._is_external_keypath(v)
    }
    try:
      assert self.scope is not None
      interms = self.scope.root.variables()['intermediates']
    except (KeyError, AssertionError):
      interms = {}
    ctx = {'preds': preds, 'interms': interms}

    readout_other_inputs = kontext.resolve_from_keypaths(
        ctx, readout_other_keypaths
    )
    return readout_batch_inputs | readout_other_inputs
