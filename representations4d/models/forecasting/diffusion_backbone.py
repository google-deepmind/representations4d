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

"""Diffusion backbone components for forecasting.

This module contains backbone networks and conditioning embedders for
hackable_diffusion-based forecasting.
"""

from collections.abc import Mapping
from typing import Any

import einops
from flax import linen as nn
import jax
import jax.numpy as jnp
from kauldron import typing as kd_typing
from kauldron.modules import knn_types

# Type aliases
Float = kd_typing.Float
typechecked = kd_typing.typechecked
ConditioningEmbeddings = Mapping[str, jax.Array]


class TransformerHDWrapperV2(nn.Module):
  """TransformerPredictor-style backbone for hackable_diffusion compatibility.

  This backbone is designed to match the TransformerPredictor from
  pixel_pred_forecast.py:
    - Time is used as a single token prepended to conditioning (not tiled)
    - Position embeddings are concatenated to both queries and keys
    - Context is projected through Dense layers

  Attributes:
    shared_token_dim: Dimension shared by all tokens (queries and keys).
    token_idx_embedding: Position embedding module (e.g., FourierEmbedding).
    transformer: The underlying cross-attention transformer.
    spatiotemporal_shape: Shape (T, H, W) for optional smoothing.
    num_smoothing_layers: Number of 3D conv smoothing layers (0 to disable).
    smoothing_kernel_size: Kernel size for smoothing convs.
  """

  shared_token_dim: int
  token_idx_embedding: knn_types.PositionEmbedding
  transformer: nn.Module
  spatiotemporal_shape: tuple[int, int, int] = (16, 14, 14)
  num_smoothing_layers: int = 2
  smoothing_kernel_size: tuple[int, int, int] = (3, 3, 3)

  @nn.compact
  @typechecked
  def __call__(
      self,
      x: Float['batch tokens dim'],
      conditioning_embeddings: ConditioningEmbeddings,
      is_training: bool,
  ) -> Float['batch tokens dim']:
    del is_training  # Unused
    input_dim = x.shape[-1]

    cross_attention_emb = conditioning_embeddings.get('cross_attention')
    if cross_attention_emb is None:
      raise ValueError(
          'cross_attention_emb must be provided when cross attention is used.'
      )
    if cross_attention_emb.ndim == 2:
      cross_attention_emb = cross_attention_emb[:, jnp.newaxis, :]

    # Extract time from adaptive_norm (single vector per batch element)
    time_emb = conditioning_embeddings.get('adaptive_norm')

    noisy_data_tokens = nn.Dense(self.shared_token_dim, name='noisy_data_proj')(
        x
    )

    # Project context features to shared dim (2-layer projection)
    conditioning_tokens = nn.Dense(
        self.shared_token_dim, name='conditioning_proj1'
    )(cross_attention_emb)
    conditioning_tokens = nn.Dense(
        self.shared_token_dim, name='conditioning_proj2'
    )(conditioning_tokens)

    # If time is available, project and prepend as a single token
    if time_emb is not None:
      time_tokens = nn.Dense(self.shared_token_dim, name='time_proj')(time_emb)
      # time_tokens: [batch, shared_token_dim] -> [batch, 1, shared_token_dim]
      time_tokens = time_tokens[..., jnp.newaxis, :]
      # Prepend time token to conditioning tokens
      conditioning_tokens = jnp.concatenate(
          [time_tokens, conditioning_tokens], axis=-2
      )

    input_pos_emb = self.token_idx_embedding(noisy_data_tokens.shape, axis=-2)
    input_tokens = jnp.concatenate([noisy_data_tokens, input_pos_emb], axis=-1)

    cond_pos_emb = self.token_idx_embedding(conditioning_tokens.shape, axis=-2)
    conditioning_tokens = jnp.concatenate(
        [conditioning_tokens, cond_pos_emb], axis=-1
    )

    outputs = self.transformer(
        queries=input_tokens, inputs_kv=conditioning_tokens
    )
    outputs = nn.Dense(input_dim, name='output_proj')(outputs)

    if self.num_smoothing_layers > 0:
      num_channels = outputs.shape[-1]
      t, h, w = self.spatiotemporal_shape

      outputs = einops.rearrange(
          outputs, 'b (t h w) c -> b t h w c', t=t, h=h, w=w
      )

      for i in range(self.num_smoothing_layers):
        residual = outputs
        outputs = nn.Conv(
            features=num_channels,
            kernel_size=self.smoothing_kernel_size,
            padding='SAME',
            name=f'smoothing_conv3d_{i}',
        )(outputs)
        outputs = nn.gelu(outputs)
        outputs = outputs + residual

      outputs = einops.rearrange(outputs, 'b t h w c -> b (t h w) c')

    return outputs


class IdentityEmbedder(nn.Module):
  """Embedder that returns conditioning without any transformation."""

  conditioning_key: str = 'label'
  num_frames: int = 16
  num_tokens: int = 196
  embedding_dim: int = 1280

  @property
  def output_shape(self) -> tuple[int, ...]:
    """Returns the output shape of the embedder, excluding the batch dim."""
    return (self.num_frames, self.num_tokens, self.embedding_dim)

  @typechecked
  def __call__(self, conditioning: Mapping[str, Any]) -> Float['...']:
    return conditioning[self.conditioning_key]
