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

"""Readout wrappers for forecasting with hackable_diffusion.

This module contains readout heads that use hackable_diffusion for
latent feature forecasting.
"""

import functools
from typing import Any

from flax import linen as nn
import jax.numpy as jnp
from kauldron import kd
from kauldron import typing as kd_typing

Float = kd_typing.Float


class HackableDiffusionReadoutWrapper(nn.Module):
  """Readout head that uses hackable_diffusion for latent forecasting.

  This wrapper:
  1. Applies LayerNorm to input features
  2. Splits features into future (to predict) and context (conditioning)
  3. During training: corrupts features, runs diffusion network, returns loss
  4. During inference: samples from the diffusion model

  Attributes:
    diffusion_network: The hackable_diffusion network.
    time_sampling: Time sampler for diffusion.
    process: Gaussian corruption process.
    sampler: Diffusion sampler for inference.
    predictive_head: Head to decode features to outputs.
    norm_scale: Whether to use scale in LayerNorm.
    norm_bias: Whether to use bias in LayerNorm.
  """

  diffusion_network: Any
  time_sampling: Any
  process: Any
  sampler: Any
  predictive_head: nn.Module
  norm_scale: bool = True
  norm_bias: bool = True
  is_training = kd.nn.train_property()

  @nn.compact
  def __call__(
      self,
      features: Float['BB T n d'],
      **kwargs,
  ):
    """Apply diffusion-based forecasting.

    Args:
      features: Stacked features [2*batch, time, tokens, dim]. First half is
        future features, second half is context.
      **kwargs: Additional arguments passed to predictive_head.

    Returns:
      Dictionary with predictions, targets, and optionally sampled futures.
    """
    # Apply LayerNorm before diffusion
    features = nn.LayerNorm(
        dtype=features.dtype,
        name='norm_encoder',
        use_scale=self.norm_scale,
        use_bias=self.norm_bias,
    )(features)

    # Split features and context - features first, context second
    features, features_context = jnp.split(features, 2, axis=0)

    # Keep original [B, T, n, d] shape for the readout head so that
    # AttentionReadout's learned temporal position embeddings work correctly
    # (axis=-3 is the T dimension). Flatten to [B, T*n, d] only for diffusion.
    features_4d = features  # [B, T, n, d]

    d = features.shape[-1]
    features_flat = jnp.reshape(features, (features.shape[0], -1, d))
    features_context_flat = jnp.reshape(
        features_context, (features_context.shape[0], -1, d)
    )

    predictive_head_output_future_sample = {}

    # Pass original 4D features to readout head for proper temporal posenc
    predictive_head_output = self.predictive_head(features_4d, **kwargs)

    # Diffusion operates on flattened [B, T*n, d] tokens
    time_rng = self.make_rng('default')
    corrupt_rng = self.make_rng('default')
    time = self.time_sampling(key=time_rng, data_spec=features_flat)
    xt, _ = self.process.corrupt(key=corrupt_rng, x0=features_flat, time=time)
    output = self.diffusion_network(
        time=time,
        xt=xt,
        conditioning={'past': features_context_flat},
        is_training=self.is_training,
    )

    if not self.is_training:
      inf_key = self.make_rng('default')
      initial_noise = self.process.sample_from_invariant(
          key=inf_key, data_spec=features_flat
      )
      network_sampler = functools.partial(
          self.diffusion_network,
          is_training=False,
      )
      samples, _ = self.sampler(
          inference_fn=network_sampler,
          rng=inf_key,
          initial_noise=initial_noise,
          conditioning={'past': features_context_flat},
      )

      # Reshape sampled features back to [B, T, n, d] for readout head
      samples_4d = jnp.reshape(samples.xt, features_4d.shape)
      predictive_head_output_future_sample = self.predictive_head(
          samples_4d, **kwargs
      )

    if not isinstance(predictive_head_output, dict):
      outputs = {'pred': predictive_head_output}
    else:
      outputs = dict(predictive_head_output)

    outputs.update({'prediction': output['x0'], 'targets': features_flat})

    if not isinstance(predictive_head_output_future_sample, dict):
      outputs['pred_future_sample'] = predictive_head_output_future_sample
    else:
      for k, v in predictive_head_output_future_sample.items():
        outputs[k + '_future_sample'] = v

    return outputs
