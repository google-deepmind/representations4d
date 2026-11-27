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

"""Vision Transformer for video."""

from collections.abc import Callable, Sequence
from typing import Optional, Union

import einops
from flax import typing as flax_typing
import flax.linen as nn
import jax
import jax.numpy as jnp
from kauldron import kontext
from kauldron import typing as kd_typing
import numpy as np

Array = flax_typing.Array
Float = kd_typing.Float
check_type = kd_typing.check_type
typechecked = kd_typing.typechecked


class MlpBlock(nn.Module):
  """Transformer MLP / feed-forward block."""

  mlp_dim: Optional[int] = None  # Defaults to 4x input dim
  dropout: float = 0.0
  dtype_mm: str = 'float32'

  @nn.compact
  def __call__(self, x, deterministic=True):
    """Applies Transformer MlpBlock module."""
    inits = dict(
        kernel_init=nn.initializers.xavier_uniform(),
        bias_init=nn.initializers.normal(stddev=1e-6),
    )

    d = x.shape[-1]
    x = nn.Dense(self.mlp_dim or 4 * d, dtype=self.dtype_mm, **inits)(x)
    x = nn.with_logical_constraint(x, ('act_batch', 'act_len', 'act_emb'))
    x = nn.gelu(x)
    x = nn.Dropout(rate=self.dropout)(x, deterministic)
    x = nn.Dense(d, dtype=self.dtype_mm, **inits)(x)
    return x


class Encoder1DBlock(nn.Module):
  """Single transformer encoder block (MHSA + MLP)."""

  mlp_dim: Optional[int] = None  # Defaults to 4x input dim
  num_heads: int = 12
  dropout: float = 0.0
  attention_fn: Callable[..., Array] = nn.dot_product_attention
  dtype_mm: str = 'float32'
  normalize_qk: bool = False

  @nn.compact
  def __call__(self, x, deterministic=True):
    out = {}
    x = nn.with_logical_constraint(x, ('act_batch', 'act_len', 'act_emb'))
    y = nn.LayerNorm()(x)
    y = out['sa'] = nn.MultiHeadDotProductAttention(
        num_heads=self.num_heads,
        kernel_init=nn.initializers.xavier_uniform(),
        deterministic=deterministic,
        dtype=self.dtype_mm,
        attention_fn=self.attention_fn,
        normalize_qk=self.normalize_qk,
    )(y, y)
    y = nn.with_logical_constraint(y, ('act_batch', 'act_len', 'act_emb'))
    y = nn.Dropout(rate=self.dropout)(y, deterministic)
    x = out['+sa'] = x + y

    y = nn.LayerNorm()(x)
    y = out['mlp'] = MlpBlock(
        mlp_dim=self.mlp_dim,
        dropout=self.dropout,
        dtype_mm=self.dtype_mm,
    )(y, deterministic)
    y = nn.with_logical_constraint(y, ('act_batch', 'act_len', 'act_emb'))
    y = nn.Dropout(rate=self.dropout)(y, deterministic)
    x = out['+mlp'] = x + y
    x = nn.with_logical_constraint(x, ('act_batch', 'act_len', 'act_emb'))
    return x, out


class Encoder(nn.Module):
  """Transformer Model Encoder for sequence to sequence translation."""

  depth: int
  mlp_dim: Optional[int] = None  # Defaults to 4x input dim
  num_heads: int = 12
  dropout: float = 0.0
  attention_fn: Callable[..., Array] = nn.dot_product_attention
  scan: bool = False
  remat_policy: str = 'nothing_saveable'
  dtype_mm: str = 'float32'
  normalize_qk: bool = False

  @nn.compact
  def __call__(self, x, deterministic=True):
    out = {}

    if self.scan:
      block = nn.remat(
          Encoder1DBlock,
          prevent_cse=False,
          static_argnums=(2,),  # 0=self, 2=deterministic
          policy=getattr(jax.checkpoint_policies, self.remat_policy, None),
      )
      x, scan_out = nn.scan(
          block,
          variable_axes={'params': 0},
          split_rngs={'params': True, 'dropout': True},
          in_axes=nn.broadcast,
          length=self.depth,
      )(
          name='encoderblock',
          dtype_mm=self.dtype_mm,
          mlp_dim=self.mlp_dim,
          num_heads=self.num_heads,
          dropout=self.dropout,
          attention_fn=self.attention_fn,
          normalize_qk=self.normalize_qk,
      )(
          x, deterministic
      )
      for lyr in range(self.depth):
        out[f'block{lyr:02d}'] = jax.tree.map(lambda o, l=lyr: o[l], scan_out)
    else:
      for lyr in range(self.depth):
        block_cur = Encoder1DBlock(
            name=f'encoderblock_{lyr}',
            dtype_mm=self.dtype_mm,
            mlp_dim=self.mlp_dim,
            num_heads=self.num_heads,
            dropout=self.dropout,
            attention_fn=self.attention_fn,
            normalize_qk=self.normalize_qk,
        )
        x, out[f'block{lyr:02d}'] = block_cur(x, deterministic)
      out['pre_ln'] = x

    return nn.LayerNorm(name='encoder_norm')(x), out


class MAPHead(nn.Module):
  """Multihead Attention Pooling."""

  mlp_dim: Optional[int] = None  # Defaults to 4x input dim
  num_heads: int = 12

  @nn.compact
  def __call__(self, x):
    n, _, d = x.shape
    probe = self.param(
        'probe', nn.initializers.xavier_uniform(), (1, 1, d), x.dtype
    )
    probe = jnp.tile(probe, [n, 1, 1])

    x = nn.MultiHeadDotProductAttention(
        num_heads=self.num_heads,
        kernel_init=nn.initializers.xavier_uniform(),
    )(probe, x)

    y = nn.LayerNorm()(x)
    x = x + MlpBlock(mlp_dim=self.mlp_dim)(y)
    return x[:, 0]


def decode_variant(variant):
  """Converts a string like 'B' or 'B/32' into a params dict."""
  if variant is None:
    return {}

  v, patch = variant, {}
  if '/' in variant:
    v, patch = variant.split('/')
    patch = {'patch_size': (int(patch), int(patch))}

  return {
      # pylint:disable=line-too-long
      'width': {
          'mu': 32,
          'Ti': 192,
          'S': 384,
          'M': 512,
          'B': 768,
          'L': 1024,
          'So400m': 1152,
          'H': 1280,
          'g': 1408,
          'g-opt': 1536,
          'G': 1664,
          'G-opt': 1536,
          'e': 1792,
      }[v],
      'depth': {
          'mu': 1,
          'Ti': 12,
          'S': 12,
          'M': 12,
          'B': 12,
          'L': 24,
          'So400m': 27,
          'H': 32,
          'g': 40,
          'g-opt': 40,
          'G': 48,
          'G-opt': 48,
          'e': 56,
      }[v],
      'mlp_dim': {
          'mu': 128,
          'Ti': 768,
          'S': 1536,
          'M': 2048,
          'B': 3072,
          'L': 4096,
          'So400m': 4304,
          'H': 5120,
          'g': 6144,
          'g-opt': 6144,
          'G': 8192,
          'G-opt': 8192,
          'e': 15360,
      }[v],
      'num_heads': {
          'mu': 2,
          'Ti': 3,
          'S': 6,
          'M': 8,
          'B': 12,
          'L': 16,
          'So400m': 16,
          'H': 16,
          'g': 16,
          'g-opt': 16,
          'G': 16,
          'G-opt': 16,
          'e': 16,
      }[v],
      # pylint:enable=line-too-long
      **patch,
  }


def posemb_sincos_3d(t, h, w, width, temperature=10_000.0, dtype=jnp.float32):
  """Follows the MoCo v3 logic."""
  assert width % 6 == 0  #  Width must be mult of 6 for sincos posemb
  z, y, x = jnp.mgrid[:t, :h, :w]
  omega = jnp.arange(width // 6) / (width // 6 - 1)
  omega = 1.0 / (temperature**omega)
  z = jnp.einsum('m,d->md', z.flatten(), omega)
  y = jnp.einsum('m,d->md', y.flatten(), omega)
  x = jnp.einsum('m,d->md', x.flatten(), omega)
  pe = jnp.concatenate(
      [jnp.sin(x), jnp.cos(x), jnp.sin(y), jnp.cos(y), jnp.sin(z), jnp.cos(z)],
      axis=1,
  )
  return jnp.asarray(pe, dtype)[None, :, :]  # (1, len, emb_dim)


def get_mae_sinusoid_encoding_table(n_position, d_hid, dtype=jnp.float32):
  """Sinusoid positional encoding table for MAE."""

  def get_position_angle_vec(position):
    return [
        position / np.power(10000, 2 * (hid_j // 2) / d_hid)
        for hid_j in range(d_hid)
    ]

  sinusoid_table = np.array(
      [get_position_angle_vec(pos_i) for pos_i in range(n_position)]
  )
  sinusoid_table[:, 0::2] = np.sin(sinusoid_table[:, 0::2])  # dim 2i
  sinusoid_table[:, 1::2] = np.cos(sinusoid_table[:, 1::2])  # dim 2i+1

  return jnp.asarray(sinusoid_table, dtype)[None, ...]


def get_posemb(self, typ, seqshape, width, name, dtype=jnp.float32):
  """Positional Embeddings."""
  if typ == 'learn':
    return self.param(
        name,
        nn.initializers.normal(stddev=1 / np.sqrt(width)),
        (1, np.prod(seqshape), width),
        dtype,
    )
  elif typ == 'sincos':
    t, h, w = seqshape
    return posemb_sincos_3d(t, h, w, width, dtype=dtype)
  elif typ == 'maesincos':
    return get_mae_sinusoid_encoding_table(
        np.prod(seqshape), width, dtype=dtype
    )
  else:
    raise ValueError(f'Unknown posemb type: {typ}')


class _Model(nn.Module):
  """ViT model."""

  num_classes: Optional[int] = None
  patch_size: Sequence[int] = (2, 16, 16)
  width: int = 768
  depth: int = 12
  mlp_dim: Optional[int] = None  # Defaults to 4x input dim
  num_heads: int = 12
  posemb: str = 'learn'  # Can also be 'sincos'
  rep_size: Union[int, bool] = False
  dropout: float = 0.0
  pool_type: str = 'gap'  # Can also be 'map' or 'tok'
  head_zeroinit: bool = True
  scan: bool = False
  remat_policy: str = 'nothing_saveable'
  dtype_mm: str = 'float32'
  spatiotemporal_attn: bool = False
  drop_ratio: float = 0.9
  tokensubsampler: nn.Module | None = None
  attention_fn: Callable[..., Array] = nn.dot_product_attention

  @nn.compact
  def __call__(self, image, *, train=False, override_drop_ratio=None):
    out = {}
    image = jnp.asarray(image, self.dtype_mm)

    # Patch extraction
    x = out['stem'] = nn.Conv(
        self.width,
        self.patch_size,
        strides=self.patch_size,
        padding='VALID',
        name='embedding',
        dtype=self.dtype_mm,
    )(image)

    n, t, h, w, c = x.shape
    x = jnp.reshape(x, [n, t * h * w, c])
    # Add posemb before adding extra token.
    x = out['with_posemb'] = x + get_posemb(
        self, self.posemb, (t, h, w), c, 'pos_embedding', x.dtype
    )

    if self.spatiotemporal_attn:
      x = jnp.reshape(x, [n, t * h * w, c])
    else:
      x = jnp.reshape(x, [n * t, h * w, c])

    if self.tokensubsampler is not None:
      x = self.tokensubsampler(x, override_drop_ratio)

    if self.pool_type == 'tok':
      cls = self.param('cls', nn.initializers.zeros, (1, 1, c), x.dtype)
      x = jnp.concatenate([jnp.tile(cls, [x.shape[0], 1, 1]), x], axis=1)

    n_, l, c = x.shape  # pylint: disable=unused-variable
    x = nn.Dropout(rate=self.dropout)(x, not train)

    x, out['encoder'] = Encoder(
        depth=self.depth,
        mlp_dim=self.mlp_dim,
        num_heads=self.num_heads,
        dropout=self.dropout,
        scan=self.scan,
        remat_policy=self.remat_policy,
        dtype_mm=self.dtype_mm,
        attention_fn=self.attention_fn,
        name='Transformer',
    )(x, deterministic=not train)
    encoded = out['encoded'] = x

    if self.pool_type == 'map':
      x = out['head_input'] = MAPHead(
          num_heads=self.num_heads, mlp_dim=self.mlp_dim
      )(x)
    elif self.pool_type == 'gap':
      x = out['head_input'] = jnp.mean(x, axis=1)
    elif self.pool_type == '0':
      x = out['head_input'] = x[:, 0]
    elif self.pool_type == 'tok':
      x = out['head_input'] = x[:, 0]
      encoded = encoded[:, 1:]
    elif self.pool_type == 'none':
      pass
    else:
      raise ValueError(f'Unknown pool type: {self.pool_type}')

    if self.tokensubsampler is None:
      x_3d = jnp.reshape(encoded, [n, t, h, w, -1])
    else:
      x_3d = x

    if self.rep_size:
      rep_size = self.width if self.rep_size is True else self.rep_size  # pylint: disable=g-bool-id-comparison
      hid = nn.Dense(rep_size, name='pre_logits')
      x_3d = nn.tanh(hid(x_3d))
      x = nn.tanh(hid(x))

    out['pre_logits_3d'] = x_3d
    out['pre_logits'] = x

    if self.num_classes:
      kernel_init = (
          nn.initializers.zeros
          if self.head_zeroinit
          else nn.linear.default_kernel_init
      )
      head = nn.Dense(self.num_classes, name='head', kernel_init=kernel_init)
      x = out['logits'] = head(x)

    return x, out


def Model(num_classes=None, *, variant=None, **kw):  # pylint: disable=invalid-name
  """Factory function."""
  return _Model(num_classes, **{**decode_variant(variant), **kw})


class ImageModelWrapper(nn.Module):
  """Wrapper for running image models on video."""

  model: nn.Module
  video: kontext.Key = 'batch.video'
  out_features: int = 1024
  aggregation: str = 'temporal_avg_pooling'
  frames_per_clip: int = 16
  patch_size: tuple[int, int, int] = (2, 16, 16)
  classifier: bool = True
  output_num_frames: int | None = None

  @typechecked
  @nn.compact
  def __call__(self, video: Float['*b t h w c']):
    out = dict()
    b_shape = video.shape[:-4]
    t_dim = video.shape[-4]
    num_clips = max(int(t_dim // self.frames_per_clip), 1)
    video = einops.rearrange(
        video, '... (n t) h w c -> (... n) t h w c', n=num_clips
    )
    check_type(video, Float['bn t_ h w c'])
    bn_dim, t_clip = video.shape[0], video.shape[1]

    out['logits'], tmp = self.model(video)
    out.update(tmp)

    first_dim = jnp.shape(out['pre_logits'])[0]
    if first_dim == bn_dim * t_clip // self.patch_size[0]:
      t_out = t_dim // (num_clips * self.patch_size[0])
    elif first_dim == bn_dim:
      t_out = 1
    else:
      raise ValueError('pre_logits has a invalid first dim')

    pre_logits = einops.rearrange(
        out['pre_logits'],
        '(b n t) d -> b n t d',
        t=t_out,
        n=num_clips,
    )

    if self.aggregation == 'temporal_avg_pooling':
      pre_logits = einops.reduce(
          pre_logits, 'b n t d -> b n d', reduction='mean'
      )
    else:
      pre_logits = pre_logits[:, :, 0, :]

    logits = nn.Dense(self.out_features, name='cls_head')(pre_logits)
    probs = nn.activation.softmax(logits, axis=-1)

    logits = einops.reduce(logits, 'b n d -> b d', reduction='mean')
    probs = einops.reduce(probs, 'b n d -> b d', reduction='mean')
    pre_logits = einops.reduce(pre_logits, 'b n d -> b d', reduction='mean')
    pre_logits_3d = einops.rearrange(
        out['pre_logits_3d'],
        '(b n) t p0 p1 m -> b (n t) p0 p1 m',
        n=num_clips,
    )
    pre_logits_btkd = einops.rearrange(
        out['pre_logits_3d'],
        '(b n) t p0 p1 m -> b (n t) (p0 p1) m',
        n=num_clips,
    )
    if self.output_num_frames:
      pre_logits_btkd = jax.image.resize(
          pre_logits_btkd,
          b_shape + (self.output_num_frames, *pre_logits_btkd.shape[2:]),
          jax.image.ResizeMethod.NEAREST,
      )

    return {
        'logits': logits,
        'probs': probs,
        'pre_logits': pre_logits,
        'pre_logits_btkd': pre_logits_btkd,
        'pre_logits_bthwd': pre_logits_3d,
    }
