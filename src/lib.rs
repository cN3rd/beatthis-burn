//! Beat and downbeat tracking using Beat This! (Foscarin, Schlüter, and Widmer, ISMIR 2024),
//! ported to burn on CPU (`flex`) from `github.com/CPJKU/beat_this`.
//!
//! Converts mono audio into a 50 Hz log-mel spectrogram, predicts frame-level beat and downbeat
//! logits in 30-second overlapping chunks, and extracts peak timestamps in seconds.

mod mel;
mod model;
mod wav;

use mel::{FPS, MelFrontend};

use std::num::NonZeroU32;
use std::path::Path;

use burn::prelude::*;
#[cfg(test)]
use burn::store::SafetensorsStore;
use burn::store::{ModuleSnapshot, PytorchStore};

use crate::model::{BeatThis, Dims, Rope};
#[expect(
    clippy::pub_use,
    clippy::useless_attribute,
    reason = "re-exports the crate's self-contained mono audio and WAV reader"
)]
pub use crate::wav::{Mono, read_wav};

/// Frames the network sees at once, 30 seconds, as it was trained.
const CHUNK: usize = 1500;
/// Frames at each end of a chunk whose predictions are dropped, since the network was never
/// trained on its input's edges.
const BORDER: usize = 6;

/// Errors returned while loading weights, resampling audio, or running inference.
#[expect(
    clippy::error_impl_error,
    reason = "this is the crate's recoverable error type for weights and resampling"
)]
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// Failed to load the checkpoint into the model.
    #[error("failed to load weights: {0}")]
    Weights(String),
    /// Failed to resample audio to the model's sample rate.
    #[error("failed to resample audio: {0}")]
    Resample(String),
    /// Inference or tensor extraction failed.
    #[error("inference failed: {0}")]
    Inference(String),
    /// Tracking was cancelled between chunks.
    #[error("tracking cancelled")]
    Cancelled,
}

/// Loaded Beat This! model ready to track beats on CPU.
#[derive(Debug)]
pub struct Tracker {
    /// Model parameters on `device`.
    model: BeatThis,
    /// Precomputed STFT window and mel filterbank on `device`.
    mel: MelFrontend,
    /// Precomputed rotary embedding tables shared across all attention layers.
    rope: Rope,
    /// CPU (`flex`) device used for inference tensors.
    device: Device,
}

/// Frame logits and detected beat/downbeat timestamps (in seconds, ascending). Every downbeat is
/// snapped to its nearest beat.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Beats {
    /// Beat logits at each 50 Hz spectrogram frame.
    pub beat_logits: Vec<f32>,
    /// Downbeat logits at each 50 Hz spectrogram frame.
    pub downbeat_logits: Vec<f32>,
    /// Beat positions in seconds.
    pub beats: Vec<f64>,
    /// Downbeat positions in seconds (subset of `beats`).
    pub downbeats: Vec<f64>,
}

impl Tracker {
    /// Load the full-size Beat This! model from a `PyTorch` Lightning checkpoint (e.g.,
    /// `final0.ckpt`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::Weights`] if the checkpoint cannot be read or does not match the model.
    pub fn from_checkpoint(path: &Path) -> Result<Self, Error> {
        // ponytail: burn-store reads a zipped PyTorch checkpoint only from a file, so this is the
        // one place the crate touches the disk; the host still chooses the file. Take the bytes
        // instead once burn-store reads a checkpoint from memory.
        let mut store = remapped(PytorchStore::from_file(path).with_top_level_key("state_dict"));
        Self::loaded(Dims::FULL, |model| {
            model
                .load_from(&mut store)
                .map(|_| ())
                .map_err(|why| Error::Weights(why.to_string()))
        })
    }

    /// Load a model of `dims` from safetensors `bytes` keyed like the `PyTorch` state dict.
    #[cfg(test)]
    fn from_safetensors(dims: Dims, bytes: Vec<u8>) -> Result<Self, Error> {
        let mut store = remapped(
            SafetensorsStore::from_bytes(Some(bytes))
                .with_from_adapter(burn::store::PyTorchToBurnAdapter),
        );
        Self::loaded(dims, |model| {
            model
                .load_from(&mut store)
                .map(|_| ())
                .map_err(|why| Error::Weights(why.to_string()))
        })
    }

    /// Construct a model of `dims` on CPU and populate its weights with `load`.
    fn loaded(
        dims: Dims,
        load: impl FnOnce(&mut BeatThis) -> Result<(), Error>,
    ) -> Result<Self, Error> {
        let device = Device::flex();
        let mel = MelFrontend::new(&device);
        let rope = Rope::new(CHUNK, dims.head);
        let mut model = BeatThis::new(dims, &device);
        load(&mut model)?;
        Ok(Self {
            model,
            mel,
            rope,
            device,
        })
    }

    /// Track beats and downbeats in `audio`, resampling to 22 050 Hz internally.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Resample`] if resampling fails, or [`Error::Inference`] if inference fails.
    pub fn track(&self, audio: &Mono) -> Result<Beats, Error> {
        self.track_until(audio, || true)
    }

    /// Track until `continue_work` returns false between 30-second chunks.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Cancelled`] when stopped, or an inference or resampling error.
    pub fn track_until(
        &self,
        audio: &Mono,
        continue_work: impl Fn() -> bool,
    ) -> Result<Beats, Error> {
        if !continue_work() {
            return Err(Error::Cancelled);
        }
        let target = NonZeroU32::new(mel::RATE)
            .ok_or_else(|| Error::Resample("invalid model sample rate".into()))?;
        let audio = audio.resampled(target).map_err(Error::Resample)?;
        if audio.samples().is_empty() {
            return Ok(Beats::default());
        }
        let flat: Vec<f32> = self
            .mel
            .forward(audio.samples(), &self.device)
            .into_data()
            .try_into_vec()
            .map_err(|why| Error::Inference(format!("reading spectrogram: {why:?}")))?;
        let spect = flat.as_chunks::<{ mel::BINS }>().0;
        let (beat_logits, downbeat_logits) = self.logits(spect, &continue_work)?;
        Ok(peaks(beat_logits, downbeat_logits))
    }

    /// Each frame's beat and downbeat logits for `spect`, frames of mel bins, found a chunk at a
    /// time with earlier chunks winning where two overlap.
    fn logits(
        &self,
        spect: &[[f32; mel::BINS]],
        continue_work: &impl Fn() -> bool,
    ) -> Result<(Vec<f32>, Vec<f32>), Error> {
        let frames = spect.len();
        let mut beat = vec![-1000.0; frames];
        let mut downbeat = vec![-1000.0; frames];
        let starts = chunk_starts(frames);
        let limit = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
        let predictions = chunk_predictions(&starts, limit, continue_work, |start| {
            let (input, len) = chunk(spect, start);
            let tensor = Tensor::<1>::from_floats(input.as_slice(), &self.device).reshape([
                1,
                len,
                mel::BINS,
            ]);
            let (beats, downbeats) = self.model.forward(tensor, &self.rope);
            Ok((floats(beats)?, floats(downbeats)?))
        })?;
        // Later chunks go first, so earlier ones overwrite them where they overlap.
        for (&start, (beats, downbeats)) in starts.iter().zip(&predictions).rev() {
            for index in BORDER..beats.len().saturating_sub(BORDER) {
                let Ok(frame) = usize::try_from(start.saturating_add(as_signed(index))) else {
                    continue;
                };
                if let (Some(slot), Some(value)) = (beat.get_mut(frame), beats.get(index)) {
                    *slot = *value;
                }
                if let (Some(slot), Some(value)) = (downbeat.get_mut(frame), downbeats.get(index)) {
                    *slot = *value;
                }
            }
        }
        Ok((beat, downbeat))
    }
}

/// The two channels of logits produced by one window.
type ChunkLogits = (Vec<f32>, Vec<f32>);

/// Run at most `limit` independent chunks at once, joining every worker before the next batch.
fn chunk_predictions(
    starts: &[isize],
    limit: usize,
    continue_work: &impl Fn() -> bool,
    work: impl Fn(isize) -> Result<ChunkLogits, Error> + Sync,
) -> Result<Vec<ChunkLogits>, Error> {
    let mut predictions = Vec::with_capacity(starts.len());
    for batch in starts.chunks(limit.max(1)) {
        if !continue_work() {
            return Err(Error::Cancelled);
        }
        std::thread::scope(|scope| {
            let infer = &work;
            let handles: Vec<_> = batch
                .iter()
                .map(|&start| scope.spawn(move || infer(start)))
                .collect();
            let mut first_error = None;
            for handle in handles {
                match handle.join() {
                    Ok(Ok(found)) => predictions.push(found),
                    Ok(Err(why)) => {
                        if first_error.is_none() {
                            first_error = Some(why);
                        }
                    }
                    Err(_) => {
                        if first_error.is_none() {
                            first_error = Some(Error::Inference("a chunk worker panicked".into()));
                        }
                    }
                }
            }
            first_error.map_or(Ok(()), Err)
        })?;
    }
    if !continue_work() {
        return Err(Error::Cancelled);
    }
    Ok(predictions)
}

/// `store` with the checkpoint's module paths renamed to the model's fields.
fn remapped<S: StoreRemap>(store: S) -> S {
    store
        .remap_key(r"^model\.", "")
        .remap_key(r"\.attnF\.", ".attn_f.")
        .remap_key(r"\.attnT\.", ".attn_t.")
        .remap_key(r"\.ffF\.", ".ff_f.")
        .remap_key(r"\.ffT\.", ".ff_t.")
        .remap_key(r"\.to_out\.0\.", ".to_out.")
        .remap_key(r"\.net\.0\.", ".norm.")
        .remap_key(r"\.net\.1\.", ".inner.")
        .remap_key(r"\.net\.4\.", ".outer.")
        .remap_key(r"\.layers\.(\d+)\.0\.", ".layers.$1.attn.")
        .remap_key(r"\.layers\.(\d+)\.1\.", ".layers.$1.ff.")
        .skip_unused()
}

/// The key remapping both stores offer, under one name.
trait StoreRemap: Sized {
    /// Rewrites checkpoint key paths from `from` to `to`.
    fn remap_key(self, from: &str, to: &str) -> Self;
    /// Leaves the checkpoint's own bookkeeping, such as `num_batches_tracked` and the rotary
    /// frequencies the model computes, unloaded.
    fn skip_unused(self) -> Self;
}

impl StoreRemap for PytorchStore {
    fn remap_key(self, from: &str, to: &str) -> Self {
        self.with_key_remapping(from, to)
    }

    fn skip_unused(self) -> Self {
        self.allow_partial(false).validate(true)
    }
}

#[cfg(test)]
impl StoreRemap for SafetensorsStore {
    fn remap_key(self, from: &str, to: &str) -> Self {
        self.with_key_remapping(from, to)
    }

    fn skip_unused(self) -> Self {
        self.allow_partial(false).validate(true)
    }
}

/// The values of a 1D tensor.
fn floats(tensor: Tensor<1>) -> Result<Vec<f32>, Error> {
    tensor
        .try_into_vec_as::<f32>()
        .map_err(|why| Error::Inference(format!("reading a chunk's logits: {why:?}")))
}

/// Where each chunk of `frames` starts, as the reference splits a piece: the first a border
/// before the start, each next overlapping the one before by the two borders, and the last
/// moved back to end at the end of the piece.
fn chunk_starts(frames: usize) -> Vec<isize> {
    let (frames, chunk, border) = (as_signed(frames), as_signed(CHUNK), as_signed(BORDER));
    let step = chunk.saturating_sub(2_isize.saturating_mul(border));
    let limit = frames
        .checked_sub(border)
        .unwrap_or_else(|| border.saturating_sub(frames).saturating_neg());
    let mut starts: Vec<isize> = std::iter::successors(Some(border.saturating_neg()), |start| {
        Some(start.saturating_add(step))
    })
    .take_while(|start| *start < limit)
    .collect();
    if frames > step
        && let Some(last) = starts.last_mut()
    {
        *last = frames.saturating_sub(chunk.saturating_sub(border));
    }
    starts
}

/// `count` as a signed chunk position, saturating if too large.
fn as_signed(count: usize) -> isize {
    isize::try_from(count).unwrap_or(isize::MAX)
}

/// The frames of the chunk starting at `start`, padded with silence where it reaches past the
/// piece's start or, by up to a border, its end, flattened; and how many frames it holds.
fn chunk(spect: &[[f32; mel::BINS]], start: isize) -> (Vec<f32>, usize) {
    let frames = as_signed(spect.len());
    let (chunk, border) = (as_signed(CHUNK), as_signed(BORDER));
    let from = start.max(0);
    let to = start.saturating_add(chunk).min(frames);
    let left = start.saturating_neg().max(0);
    let right = border
        .min(start.saturating_add(chunk).saturating_sub(frames))
        .max(0);
    let len = usize::try_from(
        left.saturating_add(to.saturating_sub(from))
            .saturating_add(right),
    )
    .unwrap_or(0);
    let mut input = Vec::with_capacity(len.saturating_mul(mel::BINS));
    let silence = [0.0; mel::BINS];
    let rows = std::iter::repeat_n(&silence, usize::try_from(left).unwrap_or(0))
        .chain(
            spect
                .get(usize::try_from(from).unwrap_or(0)..usize::try_from(to).unwrap_or(0))
                .unwrap_or_default(),
        )
        .chain(std::iter::repeat_n(
            &silence,
            usize::try_from(right).unwrap_or(0),
        ));
    for row in rows {
        input.extend_from_slice(row);
    }
    (input, len)
}

/// The beats and downbeats the logits peak at.
///
/// A peak is a frame whose logit is the largest within three frames either side and above 0, so
/// a probability above one half. Runs of neighbouring peaks merge to their mean, converted to
/// seconds before snapping each downbeat onto its nearest beat, matching upstream `Postprocessor`.
#[must_use]
pub(crate) fn peaks(beat_logits: Vec<f32>, downbeat_logits: Vec<f32>) -> Beats {
    let fps = f64::from(FPS);
    let beats: Vec<f64> = merged(&peak_frames(&beat_logits))
        .into_iter()
        .map(|frame| frame / fps)
        .collect();
    let mut downbeats: Vec<f64> = merged(&peak_frames(&downbeat_logits))
        .into_iter()
        .map(|frame| frame / fps)
        .filter_map(|downbeat| {
            beats
                .iter()
                .copied()
                .min_by(|a, b| (a - downbeat).abs().total_cmp(&(b - downbeat).abs()))
        })
        .collect();
    downbeats.dedup();
    Beats {
        beat_logits,
        downbeat_logits,
        beats,
        downbeats,
    }
}

/// The frames of `logits` that are the largest within three frames either side, and above 0.
fn peak_frames(logits: &[f32]) -> Vec<usize> {
    logits
        .iter()
        .enumerate()
        .filter(|&(frame, &value)| {
            let near = frame.saturating_sub(3)..frame.saturating_add(4).min(logits.len());
            value > 0.0
                && logits
                    .get(near)
                    .unwrap_or_default()
                    .iter()
                    .all(|other| *other <= value)
        })
        .map(|(frame, _)| frame)
        .collect()
}

/// Merge consecutive peak frames within 1 frame of the group's running mean, matching upstream
/// `deduplicate_peaks(peaks, width=1)`.
fn merged(frames: &[usize]) -> Vec<f64> {
    let mut iter = frames.iter();
    let Some(&first) = iter.next() else {
        return Vec::new();
    };
    let mut merged = Vec::new();
    let mut mean = frame_float(first);
    let mut count = 1_usize;
    for &frame in iter {
        let value = frame_float(frame);
        if value - mean <= 1.0 {
            count = count.saturating_add(1);
            mean += (value - mean) / frame_float(count);
        } else {
            merged.push(mean);
            mean = value;
            count = 1;
        }
    }
    merged.push(mean);
    merged
}

#[expect(
    clippy::as_conversions,
    clippy::cast_precision_loss,
    reason = "song-length frame positions are converted for peak averaging"
)]
/// A frame index as a floating-point value for peak averaging.
const fn frame_float(frame: usize) -> f64 {
    frame as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Little-endian floats.
    #[expect(
        clippy::little_endian_bytes,
        reason = "the reference model fixture stores float32 values in little-endian order"
    )]
    fn floats_of(bytes: &[u8]) -> Vec<f32> {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| f32::from_le_bytes(*word))
            .collect()
    }

    fn tiny() -> Tracker {
        let bytes = include_bytes!("../fixtures/tiny.safetensors").to_vec();
        Tracker::from_safetensors(Dims::TINY, bytes).unwrap()
    }

    #[test]
    fn rejects_malformed_or_wrong_sized_weights() {
        assert!(matches!(
            Tracker::from_safetensors(Dims::TINY, b"not safetensors".to_vec()),
            Err(Error::Weights(_))
        ));
        let wrong = Dims {
            stem: 16,
            ..Dims::TINY
        };
        assert!(matches!(
            Tracker::from_safetensors(
                wrong,
                include_bytes!("../fixtures/tiny.safetensors").to_vec()
            ),
            Err(Error::Weights(_))
        ));
    }

    #[test]
    fn rejects_misspelled_checkpoint_key() {
        let mut bytes = include_bytes!("../fixtures/tiny.safetensors").to_vec();
        let key = b"model.frontend.blocks.0.partial.attnF.";
        let start = bytes
            .windows(key.len())
            .position(|window| window == key)
            .unwrap();
        bytes[start.saturating_add(key.len()).saturating_sub(2)] = b'X';
        assert!(matches!(
            Tracker::from_safetensors(Dims::TINY, bytes),
            Err(Error::Weights(_))
        ));
    }

    #[test]
    fn tiny_model_matches_reference_logits() {
        let spect: Vec<[f32; mel::BINS]> = floats_of(include_bytes!("../fixtures/tiny_spect.f32"))
            .as_chunks::<{ mel::BINS }>()
            .0
            .to_vec();
        let tracker = tiny();
        let input = spect.iter().flatten().copied().collect::<Vec<_>>();
        let tensor = Tensor::<1>::from_floats(input.as_slice(), &tracker.device).reshape([
            1,
            spect.len(),
            mel::BINS,
        ]);
        let (beat, downbeat) = tracker.model.forward(tensor, &tracker.rope);
        for (got, want) in [
            (
                floats(beat).unwrap(),
                floats_of(include_bytes!("../fixtures/tiny_beat.f32")),
            ),
            (
                floats(downbeat).unwrap(),
                floats_of(include_bytes!("../fixtures/tiny_downbeat.f32")),
            ),
        ] {
            assert_eq!(got.len(), want.len());
            for (frame, (actual, expected)) in got.iter().zip(&want).enumerate() {
                assert!(
                    (actual - expected).abs() < 1e-4,
                    "frame {frame}: {actual} vs {expected}"
                );
            }
        }
    }

    #[test]
    fn chunk_starts_and_padding() {
        assert_eq!(chunk_starts(40), [-6]);
        assert_eq!(chunk_starts(3000), [-6, 1482, 1506]);
        let (input, len) = chunk(&vec![[1.0; mel::BINS]; 40], -6);
        assert_eq!(len, 52);
        assert_eq!(input.len(), 52 * mel::BINS);
        assert!(input[..6 * mel::BINS].iter().all(|value| *value == 0.0));
        assert!(input[46 * mel::BINS..].iter().all(|value| *value == 0.0));
    }

    #[test]
    fn short_piece_pads_both_edges() {
        assert_eq!(chunk_starts(2), [-6]);
        assert_eq!(chunk_starts(5), [-6]);
        let (input, count) = chunk(&[[1.0; mel::BINS]; 2], -6);
        assert_eq!(count, 14);
        assert!(input[..6 * mel::BINS].iter().all(|sample| *sample == 0.0));
        assert!(
            input[6 * mel::BINS..8 * mel::BINS]
                .iter()
                .all(|sample| (*sample - 1.0).abs() < f32::EPSILON)
        );
    }

    #[test]
    fn edge_padding_for_empty_single_and_exact_chunk() {
        assert!(chunk_starts(0).is_empty());
        assert_eq!(chunk_starts(1), [-6]);
        assert_eq!(chunk_starts(CHUNK), [-6, 6]);
        let (input, len) = chunk(&[[3.0; mel::BINS]], -6);
        assert_eq!(len, 13);
        assert!(input[..6 * mel::BINS].iter().all(|value| *value == 0.0));
        assert!(
            input[6 * mel::BINS..7 * mel::BINS]
                .iter()
                .all(|value| (*value - 3.0).abs() < f32::EPSILON)
        );
        assert!(input[7 * mel::BINS..].iter().all(|value| *value == 0.0));

        let spect = vec![[2.0; mel::BINS]; CHUNK];
        let (first, first_len) = chunk(&spect, -6);
        let (last, last_len) = chunk(&spect, 6);
        assert_eq!((first_len, last_len), (CHUNK, CHUNK));
        assert!(first[..6 * mel::BINS].iter().all(|value| *value == 0.0));
        assert!(
            first[6 * mel::BINS..]
                .iter()
                .all(|value| (*value - 2.0).abs() < f32::EPSILON)
        );
        assert!(
            last[..(CHUNK - 6) * mel::BINS]
                .iter()
                .all(|value| (*value - 2.0).abs() < f32::EPSILON)
        );
        assert!(
            last[(CHUNK - 6) * mel::BINS..]
                .iter()
                .all(|value| *value == 0.0)
        );
    }

    #[test]
    fn peaks_local_maxima_and_downbeat_snapping() {
        let mut beat = vec![-5.0; 60];
        let mut downbeat = vec![-5.0; 60];
        for frame in [10, 35] {
            beat[frame] = 2.0;
        }
        beat[20] = 1.0;
        beat[21] = 1.0;
        beat[50] = -0.5;
        downbeat[11] = 3.0;
        let found = peaks(beat, downbeat);
        assert_eq!(found.beats, [0.2, 0.41, 0.7]);
        assert_eq!(found.downbeats, [0.2]);
    }

    #[test]
    fn adjacent_peaks_merge_and_zero_excluded() {
        let found = peaks(vec![0.0, 1.0, 1.0, -1.0, 0.0, 0.0, -1.0, 2.0], vec![0.0; 8]);
        assert_eq!(found.beats, [0.03, 0.14]);
        assert!(found.downbeats.is_empty());
        let without_beats = peaks(vec![0.0, -1.0], vec![3.0, 0.0]);
        assert!(without_beats.beats.is_empty());
        assert!(without_beats.downbeats.is_empty());
    }

    #[test]
    fn merged_splits_three_consecutive_peaks_like_upstream() {
        assert_eq!(merged(&[10, 11, 12]), vec![10.5, 12.0]);
    }

    #[test]
    fn downbeat_tie_snaps_in_seconds_like_upstream() {
        let mut beat = vec![-5.0; 1620];
        let mut downbeat = vec![-5.0; 1620];
        beat[1578] = 3.0;
        beat[1600] = 3.0;
        downbeat[1589] = 1.0;
        let found = peaks(beat, downbeat);
        assert_eq!(found.beats, [31.56, 32.0]);
        assert_eq!(found.downbeats, [32.0]);
    }

    #[test]
    fn downbeats_snap_and_deduplicate() {
        let mut beat = vec![-1.0; 30];
        beat[2] = 2.0;
        beat[20] = 2.0;
        let mut downbeat = vec![-1.0; 30];
        downbeat[3] = 1.0;
        downbeat[9] = 1.0;
        downbeat[21] = 1.0;
        let found = peaks(beat, downbeat);
        assert_eq!(found.beats, [0.04, 0.4]);
        assert_eq!(found.downbeats, [0.04, 0.4]);
    }

    #[test]
    fn tracks_empty_and_resampled_short_audio() {
        let tracker = tiny();
        let at = |rate: u32, samples: Vec<f32>| Mono::new(NonZeroU32::new(rate).unwrap(), samples);
        assert_eq!(
            tracker.track(&at(mel::RATE, Vec::new())).unwrap(),
            Beats::default()
        );
        let found = tracker.track(&at(44_100, vec![0.0; 882])).unwrap();
        assert_eq!(found.beat_logits.len(), 2);
        assert_eq!(found.downbeat_logits.len(), 2);
        assert!(NonZeroU32::new(0).is_none());
    }

    #[test]
    fn tracks_multi_chunk_piece() {
        let tracker = tiny();
        let spect = vec![[0.5; mel::BINS]; 1600];
        let (beat, downbeat) = tracker.logits(&spect, &|| true).unwrap();
        assert_eq!((beat.len(), downbeat.len()), (1600, 1600));
        assert!(beat.iter().all(|logit| *logit > -1000.0));
    }

    #[test]
    fn chunk_error_propagates() {
        let result = chunk_predictions(&[0, 1], 2, &|| true, |start| {
            if start == 1 {
                Err(Error::Inference("tensor conversion failed".into()))
            } else {
                Ok((vec![1.0], vec![1.0]))
            }
        });
        assert!(matches!(result, Err(Error::Inference(why)) if why == "tensor conversion failed"));
    }

    #[test]
    fn chunk_panic_returns_inference_error() {
        let result = chunk_predictions(&[0], 1, &|| true, |_| -> Result<_, Error> {
            panic!("worker failed");
        });
        assert!(matches!(result, Err(Error::Inference(_))));
    }

    #[test]
    fn chunk_concurrency_bounded_and_cancellable() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let active = AtomicUsize::new(0);
        let peak = AtomicUsize::new(0);
        let completed = AtomicUsize::new(0);
        let result = chunk_predictions(
            &[0, 1, 2, 3],
            2,
            &|| completed.load(Ordering::SeqCst) < 2,
            |_| {
                let now = active.fetch_add(1, Ordering::SeqCst) + 1;
                peak.fetch_max(now, Ordering::SeqCst);
                std::thread::yield_now();
                active.fetch_sub(1, Ordering::SeqCst);
                completed.fetch_add(1, Ordering::SeqCst);
                Ok((vec![1.0], vec![1.0]))
            },
        );
        assert!(matches!(result, Err(Error::Cancelled)));
        assert_eq!(completed.load(Ordering::SeqCst), 2);
        assert!(peak.load(Ordering::SeqCst) <= 2);
    }

    #[test]
    fn cancelled_track_skips_inference() {
        let tracker = tiny();
        let audio = Mono::new(NonZeroU32::new(mel::RATE).unwrap(), vec![0.0; 320]);
        assert!(matches!(
            tracker.track_until(&audio, || false),
            Err(Error::Cancelled)
        ));
    }

    #[test]
    fn cancel_during_last_chunk_returns_cancelled() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let cancelled = AtomicBool::new(false);
        let result = chunk_predictions(&[0], 1, &|| !cancelled.load(Ordering::Relaxed), |_| {
            cancelled.store(true, Ordering::Relaxed);
            Ok((vec![0.0], vec![0.0]))
        });
        assert!(matches!(result, Err(Error::Cancelled)));
    }
}
