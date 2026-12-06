//! Log-mel spectrogram matching Beat This! (`torchaudio.transforms.MelSpectrogram`):
//! 22 050 Hz mono audio, 1024-sample periodic Hann window, 441-sample hop (50 FPS), centered
//! reflect padding, `normalized="frame_length"` (`1 / sqrt(1024)`), 128 Slaney mel bands from
//! 30 Hz to 11 kHz without area normalization, and `ln(1 + 1000 x)`.

use std::f64::consts::PI;

use burn::prelude::*;
use burn::signal::{StftOptions, stft};
use burn::tensor::TensorData;
use burn::tensor::module::linear;

/// Sample rate expected by the model (Hz).
pub(crate) const RATE: u32 = 22_050;
/// Spectrogram and prediction frame rate (Hz).
pub(crate) const FPS: u32 = 50;
/// Number of mel bands per frame.
pub(crate) const BINS: usize = 128;
/// STFT window / FFT length in samples.
const WINDOW: usize = 1024;
/// STFT hop length in samples.
const HOP: usize = 441;
/// Number of one-sided FFT bins (`WINDOW / 2 + 1`).
const FFT_BINS: usize = WINDOW.div_euclid(2) + 1;
/// Lower edge of the mel filterbank in Hz.
const F_MIN: f64 = 30.0;
/// Upper edge of the mel filterbank in Hz.
const F_MAX: f64 = 11_000.0;
/// Scale applied to mel magnitudes before `ln(1 + x)`.
const LOG_MULTIPLIER: f32 = 1000.0;
/// Frame-length STFT normalization (`1 / sqrt(1024)`).
const INV_SQRT_WINDOW: f32 = 1.0 / 32.0;

/// Precomputed Hann window and Slaney mel filterbank for [`RATE`] Hz audio.
#[derive(Debug)]
pub(crate) struct MelFrontend {
    /// Periodic Hann window, `[WINDOW]`.
    hann: Tensor<1>,
    /// Slaney mel filterbank, `[FFT_BINS, BINS]`.
    bank: Tensor<2>,
}

impl MelFrontend {
    /// Build the Hann window and mel filterbank on `device`.
    pub(crate) fn new(device: &Device) -> Self {
        let hann = Tensor::from_data(TensorData::new(hann_window(), [WINDOW]), device);
        let bank = Tensor::from_data(TensorData::new(filterbank(), [FFT_BINS, BINS]), device);
        Self { hann, bank }
    }

    /// Compute the `[frames, BINS]` log-mel spectrogram of mono `samples` at [`RATE`] Hz.
    pub(crate) fn forward(&self, samples: &[f32], device: &Device) -> Tensor<2> {
        let pad = WINDOW.div_euclid(2);
        let (signal, center) = if samples.len() > pad {
            (
                Tensor::<2>::from_data(
                    TensorData::new(samples.to_vec(), [1, samples.len()]),
                    device,
                ),
                true,
            )
        } else {
            let padded = reflected(samples, pad);
            let len = padded.len();
            (
                Tensor::<2>::from_data(TensorData::new(padded, [1, len]), device),
                false,
            )
        };
        let spec = stft(
            signal,
            Some(self.hann.clone()),
            StftOptions {
                n_fft: WINDOW,
                hop_length: HOP,
                win_length: None,
                center,
                onesided: true,
            },
        );
        let mag = spec
            .powi_scalar(2)
            .sum_dim(3)
            .squeeze_dim::<3>(3)
            .sqrt()
            .mul_scalar(INV_SQRT_WINDOW);
        linear(mag, self.bank.clone(), None)
            .mul_scalar(LOG_MULTIPLIER)
            .log1p()
            .squeeze_dim::<2>(0)
    }
}

#[expect(
    clippy::as_conversions,
    clippy::cast_precision_loss,
    reason = "FFT and mel bin positions fit in a small integer"
)]
/// FFT and filterbank indices as floating-point positions.
const fn count_float(count: usize) -> f64 {
    count as f64
}

#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "window and filterbank weights are stored as f32 tensors"
)]
/// Narrow `f64` weight to `f32`.
const fn narrow_float(value: f64) -> f32 {
    value as f32
}

/// Reflect-pad short signals (`len <= WINDOW / 2`) matching `PyTorch`'s reflect padding.
fn reflected(samples: &[f32], pad: usize) -> Vec<f32> {
    let len = samples.len();
    let at = |index: isize| -> f32 {
        let last = isize::try_from(len).unwrap_or(isize::MAX).saturating_sub(1);
        let mut reflected_index = index;
        while reflected_index < 0 || reflected_index > last {
            reflected_index = if reflected_index < 0 {
                reflected_index.saturating_neg()
            } else {
                last.saturating_mul(2).saturating_sub(reflected_index)
            };
            if last == 0 {
                reflected_index = 0;
            }
        }
        usize::try_from(reflected_index)
            .ok()
            .and_then(|position| samples.get(position))
            .copied()
            .unwrap_or(0.0)
    };
    let pad = isize::try_from(pad).unwrap_or(0);
    let len = isize::try_from(len).unwrap_or(0);
    (pad.saturating_neg()..len.saturating_add(pad))
        .map(at)
        .collect()
}

/// Periodic Hann window of length [`WINDOW`].
fn hann_window() -> Vec<f32> {
    let size = count_float(WINDOW);
    (0..WINDOW)
        .map(|n| narrow_float(0.5 - 0.5 * (2.0 * PI * count_float(n) / size).cos()))
        .collect()
}

/// Hertz to Slaney mel scale: linear below 1 kHz, logarithmic above.
fn mel(hz: f64) -> f64 {
    let linear = hz * 3.0 / 200.0;
    if hz < 1000.0 {
        linear
    } else {
        15.0 + (hz / 1000.0).ln() * 27.0 / 6.4_f64.ln()
    }
}

/// Slaney mel scale to hertz.
fn hz(mel: f64) -> f64 {
    if mel < 15.0 {
        mel * 200.0 / 3.0
    } else {
        1000.0 * ((mel - 15.0) * 6.4_f64.ln() / 27.0).exp()
    }
}

/// Row-major `[FFT_BINS, BINS]` Slaney triangular mel filterbank matching
/// `torchaudio.functional.melscale_fbanks` without area normalization.
// ponytail: 40 lines of Slaney filterbank math pinned by parity fixtures; avoids pulling in
// `mel_spec` (+ `image` / `cc`) just for one static filterbank table.
fn filterbank() -> Vec<f32> {
    let nyquist = f64::from(RATE) / 2.0;
    let freqs: Vec<f64> = (0..FFT_BINS)
        .map(|bin| nyquist * count_float(bin) / count_float(FFT_BINS.saturating_sub(1)))
        .collect();
    let (low, high) = (mel(F_MIN), mel(F_MAX));
    let edges: Vec<f64> = (0..BINS.saturating_add(2))
        .map(
            |edge| hz(low + (high - low) * count_float(edge) / count_float(BINS.saturating_add(1))),
        )
        .collect();
    let mut bank = Vec::with_capacity(FFT_BINS.saturating_mul(BINS));
    for &freq in &freqs {
        for tri in edges.windows(3) {
            if let &[left, centre, right] = tri {
                let rising = (freq - left) / (centre - left);
                let falling = (right - freq) / (right - centre);
                bank.push(narrow_float(rising.min(falling).max(0.0)));
            }
        }
    }
    bank
}

#[cfg(test)]
mod tests {
    use super::*;

    fn log_mel_vec(samples: &[f32]) -> Vec<[f32; BINS]> {
        if samples.is_empty() {
            return Vec::new();
        }
        let device = Device::flex();
        let frontend = MelFrontend::new(&device);
        let flat: Vec<f32> = frontend
            .forward(samples, &device)
            .into_data()
            .try_into_vec()
            .unwrap();
        flat.as_chunks::<BINS>().0.to_vec()
    }

    /// One second at 22 050 Hz: a 440 Hz tone at half scale, and a click every quarter second,
    /// as the fixture script builds it.
    fn signal() -> Vec<f32> {
        let rate: u32 = 22_050;
        let mut samples: Vec<f64> = (0..rate)
            .map(|n| 0.5 * (2.0 * PI * 440.0 * f64::from(n) / f64::from(rate)).sin())
            .collect();
        // The script's clicks start every rate // 4 samples.
        for start in (0..rate).step_by(5512) {
            for n in start..start.saturating_add(32).min(rate) {
                samples[usize::try_from(n).unwrap()] +=
                    0.4 * (1.0 - f64::from(n.saturating_sub(start)) / 32.0);
            }
        }
        samples.into_iter().map(narrow_float).collect()
    }

    #[test]
    #[expect(
        clippy::little_endian_bytes,
        reason = "the reference spectrogram fixture stores little-endian float32 values"
    )]
    fn spectrogram_matches_reference() {
        let want: Vec<f32> = include_bytes!("../fixtures/mel.f32")
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| f32::from_le_bytes(*word))
            .collect();
        let got = log_mel_vec(&signal());
        assert_eq!(got.len() * BINS, want.len());
        for (index, (actual, expected)) in got.iter().flatten().zip(&want).enumerate() {
            assert!(
                (actual - expected).abs() < 1e-3 * expected.abs().max(1.0),
                "frame {}, band {}: {actual} vs {expected}",
                index.div_euclid(BINS),
                index.rem_euclid(BINS)
            );
        }
    }

    #[test]
    fn frame_count_and_reflect_pad() {
        assert_eq!(log_mel_vec(&vec![0.0; 22_050]).len(), 51);
        assert_eq!(log_mel_vec(&vec![0.0; 440]).len(), 1);
        assert!(log_mel_vec(&[]).is_empty());
        assert_eq!(
            reflected(&[1.0, 2.0, 3.0], 2),
            [3.0, 2.0, 1.0, 2.0, 3.0, 2.0, 1.0]
        );
    }

    #[test]
    fn silence_and_single_sample_are_finite() {
        let silent = log_mel_vec(&[0.0]);
        assert_eq!(silent.len(), 1);
        assert!(silent[0].iter().all(|band| band.abs() < f32::EPSILON));
        let single = log_mel_vec(&[1.0]);
        assert_eq!(single.len(), 1);
        assert!(single[0].iter().all(|band| band.is_finite()));
        assert!(single[0].iter().any(|band| *band > 0.0));
    }
}
