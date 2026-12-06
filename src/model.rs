//! The Beat This! network as the reference defines it in `beat_this/model`: a convolutional stem
//! over the spectrogram, three blocks that each attend across frequency and then across time
//! before halving the frequencies, six transformer layers over time, and one linear head whose
//! downbeat logit is added to its beat logit. Every attention rotates its queries and keys with
//! the same rotary embedding. Field names follow the checkpoint's module paths, so its weights
//! load by name once `lib.rs` remaps a few.

use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::{
    BatchNorm, BatchNormConfig, Linear, LinearConfig, PaddingConfig2d, RmsNorm, RmsNormConfig,
};
use burn::prelude::*;
use burn::tensor::TensorData;
use burn::tensor::activation::gelu;
use burn::tensor::module::attention;
use burn::tensor::ops::AttentionModuleOptions;

use crate::mel::BINS;

/// Model architecture dimensions.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Dims {
    /// Stem output channels; each frontend block doubles them.
    pub(crate) stem: usize,
    /// Attention head width.
    pub(crate) head: usize,
    /// Transformer hidden dimension.
    pub(crate) transformer: usize,
    /// Number of temporal transformer layers.
    pub(crate) layers: usize,
    /// Feed-forward expansion factor.
    pub(crate) ff_mult: usize,
}

impl Dims {
    /// Full released Beat This! model dimensions.
    pub(crate) const FULL: Self = Self {
        stem: 32,
        head: 32,
        transformer: 512,
        layers: 6,
        ff_mult: 4,
    };

    /// Small test model matching `fixtures/tiny.safetensors`.
    #[cfg(test)]
    pub(crate) const TINY: Self = Self {
        stem: 8,
        head: 8,
        transformer: 16,
        layers: 1,
        ff_mult: 4,
    };
}

/// `RMSNorm` matching upstream `F.normalize(x, dim=-1, eps=1e-12) * sqrt(size) * gamma`.
fn rms_norm(size: usize, device: &Device) -> RmsNorm {
    RmsNormConfig::new(size).with_epsilon(1e-12).init(device)
}

#[expect(
    clippy::as_conversions,
    clippy::cast_precision_loss,
    reason = "network dimensions and chunk positions are converted to floating-point angles"
)]
/// `width` as an angle-compatible floating-point value.
const fn width_float(width: usize) -> f64 {
    width as f64
}

#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "rotary angles are stored as f32 tensors"
)]
/// `angle` narrowed to the precision of burn's angle tensors.
const fn angle_float(angle: f64) -> f32 {
    angle as f32
}

/// Pre-norm GELU feed-forward block.
#[derive(Module, Debug)]
struct FeedForward {
    /// Normalisation applied before the two projections.
    norm: RmsNorm,
    /// Projection to `mult` times the input width.
    inner: Linear,
    /// Projection back to the input width.
    outer: Linear,
}

impl FeedForward {
    /// A feed-forward block of width `dim` with expansion factor `mult`.
    fn new(dim: usize, mult: usize, device: &Device) -> Self {
        Self {
            norm: rms_norm(dim, device),
            inner: LinearConfig::new(dim, dim.saturating_mul(mult)).init(device),
            outer: LinearConfig::new(dim.saturating_mul(mult), dim).init(device),
        }
    }

    /// `x` after normalisation, expansion, GELU and projection to its original width.
    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        self.outer
            .forward(gelu(self.inner.forward(self.norm.forward(x))))
    }
}

/// Self-attention over a sequence, its queries and keys rotated by position, each head's
/// output gated by a sigmoid of the normalised input.
#[derive(Module, Debug)]
struct Attention {
    /// Normalisation shared by the query and gate projections.
    norm: RmsNorm,
    /// Packed projections of queries, keys and values for all heads.
    to_qkv: Linear,
    /// One sigmoid gate per attention head.
    to_gates: Linear,
    /// Projection from the combined heads to the input width.
    to_out: Linear,
    /// Number of heads fitted into the input width.
    heads: usize,
    /// Feature width of each head.
    head: usize,
}

impl Attention {
    /// Rotary, gated attention over `dim` features in heads of width `head`.
    fn new(dim: usize, head: usize, device: &Device) -> Self {
        let heads = dim.div_euclid(head);
        Self {
            norm: rms_norm(dim, device),
            to_qkv: LinearConfig::new(dim, 3_usize.saturating_mul(heads).saturating_mul(head))
                .with_bias(false)
                .init(device),
            to_gates: LinearConfig::new(dim, heads).init(device),
            to_out: LinearConfig::new(heads.saturating_mul(head), dim)
                .with_bias(false)
                .init(device),
            heads,
            head,
        }
    }

    /// `x` of `[batch, sequence, dim]` attended.
    fn forward(&self, x: Tensor<3>, rope: &Rope) -> Tensor<3> {
        let [batch, len, _] = x.dims();
        let (heads, head) = (self.heads, self.head);
        let device = x.device();
        let normalized = self.norm.forward(x);
        let qkv = self.to_qkv.forward(normalized.clone());
        let (q, k, v) = rope.split_qkv(qkv, batch, len, heads, head, &device);
        let out = attention(q, k, v, None, None, None, AttentionModuleOptions::default());
        let out = gate_and_merge(out, self.to_gates.forward(normalized), &device);
        self.to_out.forward(out)
    }
}

/// Apply per-head sigmoid gates and transpose `[batch, heads, len, head]` attention output into
/// contiguous `[batch, len, heads * head]` in one pass.
#[expect(
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    reason = "indices stay strictly within [batch, heads, len, head] and [batch, len, heads]"
)]
fn gate_and_merge(out: Tensor<4>, raw_gates: Tensor<3>, device: &Device) -> Tensor<3> {
    let [batch, heads, len, head] = out.dims();
    let dim = heads * head;
    let src = out
        .into_data()
        .try_into_vec::<f32>()
        .unwrap_or_else(|_| Vec::new());
    let gates = raw_gates
        .into_data()
        .try_into_vec::<f32>()
        .unwrap_or_else(|_| Vec::new());
    let mut merged = vec![0.0_f32; batch * len * dim];
    for b in 0..batch {
        let b_out = b * heads * len * head;
        let b_gate = b * len * heads;
        let b_dst = b * len * dim;
        for t in 0..len {
            let g_row = &gates[b_gate + t * heads..b_gate + (t + 1) * heads];
            let dst_t = b_dst + t * dim;
            for (h, &raw_gate) in g_row.iter().enumerate() {
                let g = 1.0_f32 / (1.0_f32 + (-raw_gate).exp());
                let s_off = b_out + (h * len + t) * head;
                let d_off = dst_t + h * head;
                for (dst, &val) in merged[d_off..d_off + head]
                    .iter_mut()
                    .zip(&src[s_off..s_off + head])
                {
                    *dst = val * g;
                }
            }
        }
    }
    Tensor::from_data(TensorData::new(merged, [batch, len, dim]), device)
}

/// Precomputed rotary cosines and sines (`[max_len, head_dim / 2]`) on host for fused QKV split
/// and interleaved-pair rotation.
#[derive(Debug)]
pub(crate) struct Rope {
    /// Cosines for positions `0..max_len`, row-major `[max_len, pairs]`.
    cos: Vec<f32>,
    /// Sines for positions `0..max_len`, row-major `[max_len, pairs]`.
    sin: Vec<f32>,
    /// Head width this table was built for.
    head_dim: usize,
    /// Number of precomputed positions.
    max_len: usize,
}

impl Rope {
    /// Precompute rotary tables for `max_len` positions and `head_dim` head width.
    pub(crate) fn new(max_len: usize, head_dim: usize) -> Self {
        let pairs = head_dim.div_euclid(2);
        let inv_freq: Vec<f64> = (0..pairs)
            .map(|pair| 1.0 / 10_000_f64.powf(2.0 * width_float(pair) / width_float(head_dim)))
            .collect();
        let mut cos = Vec::with_capacity(max_len.saturating_mul(pairs));
        let mut sin = Vec::with_capacity(max_len.saturating_mul(pairs));
        for position in 0..max_len {
            let pos = width_float(position);
            for &rate in &inv_freq {
                let angle = pos * rate;
                cos.push(angle_float(angle.cos()));
                sin.push(angle_float(angle.sin()));
            }
        }
        Self {
            cos,
            sin,
            head_dim,
            max_len,
        }
    }

    /// Split `[batch, len, 3 * heads * head]` packed QKV into contiguous `[batch, heads, len, head]`
    /// `(q, k, v)` tensors while rotating interleaved pairs of `q` and `k` in a single pass.
    #[expect(
        clippy::indexing_slicing,
        clippy::arithmetic_side_effects,
        reason = "indices stay strictly within [batch, len, 3 * heads * head] and precomputed tables"
    )]
    fn split_qkv(
        &self,
        qkv: Tensor<3>,
        batch: usize,
        len: usize,
        heads: usize,
        head: usize,
        device: &Device,
    ) -> (Tensor<4>, Tensor<4>, Tensor<4>) {
        let grown;
        let (cos_tab, sin_tab): (&[f32], &[f32]) = if len <= self.max_len && head == self.head_dim {
            (&self.cos, &self.sin)
        } else {
            grown = Self::new(len, head);
            (&grown.cos, &grown.sin)
        };
        let src = qkv
            .into_data()
            .try_into_vec::<f32>()
            .unwrap_or_else(|_| Vec::new());
        let dim = heads * head;
        let row_stride = 3 * dim;
        let out_len = batch * heads * len * head;
        let pairs = head.div_euclid(2);
        let mut q_buf = vec![0.0_f32; out_len];
        let mut k_buf = vec![0.0_f32; out_len];
        let mut v_buf = vec![0.0_f32; out_len];

        for b in 0..batch {
            let b_src = b * len * row_stride;
            let b_dst = b * heads * len * head;
            for t in 0..len {
                let t_src = b_src + t * row_stride;
                let cs_base = t * pairs;
                let cos = &cos_tab[cs_base..cs_base + pairs];
                let sin = &sin_tab[cs_base..cs_base + pairs];
                for h in 0..heads {
                    let h_off = h * head;
                    let dst = b_dst + (h * len + t) * head;
                    let q_src = &src[t_src + h_off..t_src + h_off + head];
                    let k_src = &src[t_src + dim + h_off..t_src + dim + h_off + head];
                    let v_src = &src[t_src + 2 * dim + h_off..t_src + 2 * dim + h_off + head];
                    let q_dst = &mut q_buf[dst..dst + head];
                    let k_dst = &mut k_buf[dst..dst + head];
                    for i in 0..pairs {
                        let c = cos[i];
                        let s = sin[i];
                        let (qe, qo) = (q_src[2 * i], q_src[2 * i + 1]);
                        q_dst[2 * i] = qe * c - qo * s;
                        q_dst[2 * i + 1] = qo * c + qe * s;
                        let (ke, ko) = (k_src[2 * i], k_src[2 * i + 1]);
                        k_dst[2 * i] = ke * c - ko * s;
                        k_dst[2 * i + 1] = ko * c + ke * s;
                    }
                    v_buf[dst..dst + head].copy_from_slice(v_src);
                }
            }
        }
        let shape = [batch, heads, len, head];
        (
            Tensor::from_data(TensorData::new(q_buf, shape), device),
            Tensor::from_data(TensorData::new(k_buf, shape), device),
            Tensor::from_data(TensorData::new(v_buf, shape), device),
        )
    }
}

/// Attention and feed-forward across frequency, then across time, each added to its input.
#[derive(Module, Debug)]
struct PartialFt {
    /// Attention across mel frequencies at each time step.
    attn_f: Attention,
    /// Feed-forward projection after frequency attention.
    ff_f: FeedForward,
    /// Attention across time at each mel frequency.
    attn_t: Attention,
    /// Feed-forward projection after time attention.
    ff_t: FeedForward,
}

impl PartialFt {
    /// Frequency and time residual blocks operating on `dim` channels.
    fn new(dim: usize, head: usize, device: &Device) -> Self {
        Self {
            attn_f: Attention::new(dim, head, device),
            ff_f: FeedForward::new(dim, 4, device),
            attn_t: Attention::new(dim, head, device),
            ff_t: FeedForward::new(dim, 4, device),
        }
    }

    /// `x` of `[batch, channels, freqs, time]`.
    #[expect(
        clippy::arithmetic_side_effects,
        reason = "tensor additions are the network's residual connections"
    )]
    fn forward(&self, x: Tensor<4>, rope: &Rope) -> Tensor<4> {
        let [batch, channels, freqs, time] = x.dims();
        let sequence =
            x.permute([0, 3, 2, 1])
                .reshape([batch.saturating_mul(time), freqs, channels]);
        let sequence = sequence.clone() + self.attn_f.forward(sequence, rope);
        let sequence = sequence.clone() + self.ff_f.forward(sequence);
        let sequence = sequence
            .reshape([batch, time, freqs, channels])
            .permute([0, 2, 1, 3])
            .reshape([batch.saturating_mul(freqs), time, channels]);
        let sequence = sequence.clone() + self.attn_t.forward(sequence, rope);
        let sequence = sequence.clone() + self.ff_t.forward(sequence);
        sequence
            .reshape([batch, freqs, time, channels])
            .permute([0, 3, 1, 2])
    }
}

/// Across frequency and time, then a convolution halving the frequencies and doubling the
/// channels.
#[derive(Module, Debug)]
struct FrontendBlock {
    /// Frequency and time residual attention before downsampling.
    partial: PartialFt,
    /// Convolution halving the frequency count and doubling channels.
    conv2d: Conv2d,
    /// Normalisation of the doubled channels.
    norm: BatchNorm,
}

impl FrontendBlock {
    /// One frequency-halving block starting with `dim` channels.
    fn new(dim: usize, head: usize, device: &Device) -> Self {
        Self {
            partial: PartialFt::new(dim, head, device),
            conv2d: Conv2dConfig::new([dim, dim.saturating_mul(2)], [2, 3])
                .with_stride([2, 1])
                .with_padding(PaddingConfig2d::Explicit(0, 1, 0, 1))
                .with_bias(false)
                .init(device),
            norm: BatchNormConfig::new(dim.saturating_mul(2)).init(device),
        }
    }

    /// `x` after attention, downsampling, normalisation and GELU.
    fn forward(&self, x: Tensor<4>, rope: &Rope) -> Tensor<4> {
        gelu(
            self.norm
                .forward(self.conv2d.forward(self.partial.forward(x, rope))),
        )
    }
}

/// Normalise each mel band, then a convolution over four bands at a time.
#[derive(Module, Debug)]
struct Stem {
    /// Normalisation across the input's mel bands.
    bn1d: BatchNorm,
    /// Strided convolution reducing mel bands by four.
    conv2d: Conv2d,
    /// Normalisation across the stem's output channels.
    bn2d: BatchNorm,
}

impl Stem {
    /// The spectrogram-to-channel projection at width `stem`.
    fn new(stem: usize, device: &Device) -> Self {
        Self {
            bn1d: BatchNormConfig::new(BINS).init(device),
            conv2d: Conv2dConfig::new([1, stem], [4, 3])
                .with_stride([4, 1])
                .with_padding(PaddingConfig2d::Explicit(0, 1, 0, 1))
                .with_bias(false)
                .init(device),
            bn2d: BatchNormConfig::new(stem).init(device),
        }
    }

    /// `x` of `[batch, time, bins]` as `[batch, channels, bins / 4, time]`.
    fn forward(&self, x: Tensor<3>) -> Tensor<4> {
        let x = self.bn1d.forward(x.swap_dims(1, 2)).unsqueeze_dim::<4>(1);
        gelu(self.bn2d.forward(self.conv2d.forward(x)))
    }
}

/// The spectrogram stem and three frequency-halving blocks, projected into transformer width.
#[derive(Module, Debug)]
struct Frontend {
    /// First convolution from mel bands into channels.
    stem: Stem,
    /// Three blocks of attention and frequency downsampling.
    blocks: Vec<FrontendBlock>,
    /// Flattens each time step's channels and frequencies into transformer width.
    linear: Linear,
}

impl Frontend {
    /// A frontend with the channel and attention widths in `dims`.
    fn new(dims: Dims, device: &Device) -> Self {
        let blocks = (0..3)
            .map(|block| FrontendBlock::new(dims.stem << block, dims.head, device))
            .collect();
        // Three blocks double the stem's channels and halve its quarter of the bands each.
        let channels = dims.stem << 3;
        let freqs = BINS.div_euclid(4) >> 3;
        Self {
            stem: Stem::new(dims.stem, device),
            blocks,
            linear: LinearConfig::new(channels.saturating_mul(freqs), dims.transformer)
                .init(device),
        }
    }

    /// Mel frames `x` projected into one transformer-width vector per time step.
    fn forward(&self, x: Tensor<3>, rope: &Rope) -> Tensor<3> {
        let mut x = self.stem.forward(x);
        for block in &self.blocks {
            x = block.forward(x, rope);
        }
        let [batch, channels, freqs, time] = x.dims();
        let x = x
            .permute([0, 3, 1, 2])
            .reshape([batch, time, channels.saturating_mul(freqs)]);
        self.linear.forward(x)
    }
}

/// One attention and feed-forward residual pair over time.
#[derive(Module, Debug)]
struct Layer {
    /// Rotary self-attention across time.
    attn: Attention,
    /// Feed-forward network after attention.
    ff: FeedForward,
}

/// Stacked temporal residual pairs with a final RMS normalisation.
#[derive(Module, Debug)]
struct Transformer {
    /// The `dims.layers` attention and feed-forward pairs.
    layers: Vec<Layer>,
    /// Output normalisation after the last residual pair.
    norm: RmsNorm,
}

impl Transformer {
    /// `dims.layers` temporal blocks of width `dims.transformer`.
    fn new(dims: Dims, device: &Device) -> Self {
        let layers = std::iter::repeat_with(|| Layer {
            attn: Attention::new(dims.transformer, dims.head, device),
            ff: FeedForward::new(dims.transformer, dims.ff_mult, device),
        })
        .take(dims.layers)
        .collect();
        Self {
            layers,
            norm: rms_norm(dims.transformer, device),
        }
    }

    #[expect(
        clippy::arithmetic_side_effects,
        reason = "tensor additions are the transformer's residual connections"
    )]
    /// `x` after temporal residual layers and final normalisation.
    fn forward(&self, x: Tensor<3>, rope: &Rope) -> Tensor<3> {
        let mut transformed = x;
        for layer in &self.layers {
            transformed = layer.attn.forward(transformed.clone(), rope) + transformed;
            transformed = layer.ff.forward(transformed.clone()) + transformed;
        }
        self.norm.forward(transformed)
    }
}

/// Output head projecting hidden states to beat and downbeat logits (adding downbeat to beat).
#[derive(Module, Debug)]
struct SumHead {
    /// Linear projection to `[beat, downbeat]` logits.
    beat_downbeat_lin: Linear,
}

/// Full Beat This! network whose field names match the released checkpoint paths.
#[derive(Module, Debug)]
pub(crate) struct BeatThis {
    /// Convolutional stem and frequency-halving attention blocks.
    frontend: Frontend,
    /// Temporal transformer layers.
    transformer_blocks: Transformer,
    /// Beat and downbeat output head.
    task_heads: SumHead,
}

impl BeatThis {
    /// Initialize an empty model with `dims` on `device` ready to load checkpoint weights.
    pub(crate) fn new(dims: Dims, device: &Device) -> Self {
        Self {
            frontend: Frontend::new(dims, device),
            transformer_blocks: Transformer::new(dims, device),
            task_heads: SumHead {
                beat_downbeat_lin: LinearConfig::new(dims.transformer, 2).init(device),
            },
        }
    }

    /// Beat and downbeat logits `[time]` for `spect` of shape `[1, time, bins]`.
    #[expect(
        clippy::arithmetic_side_effects,
        reason = "tensor addition combines beat and downbeat logits elementwise"
    )]
    pub(crate) fn forward(&self, spect: Tensor<3>, rope: &Rope) -> (Tensor<1>, Tensor<1>) {
        let x = self
            .transformer_blocks
            .forward(self.frontend.forward(spect, rope), rope);
        let [_, time, _] = x.dims();
        let logits = self
            .task_heads
            .beat_downbeat_lin
            .forward(x)
            .reshape([time, 2]);
        let downbeat = logits.clone().narrow(1, 1, 1).reshape([time]);
        let beat = logits.narrow(1, 0, 1).reshape([time]) + downbeat.clone();
        (beat, downbeat)
    }
}
