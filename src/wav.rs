//! Self-contained WAV reader and band-limited mono resampler.

use std::io::{self, Read};
use std::num::NonZeroU32;

use audioadapter_buffers::owned::InterleavedOwned;
use rubato::{Fft, FixedSync, Resampler};

/// Mono audio samples with their sample rate in hertz.
#[derive(Clone, Debug, PartialEq)]
pub struct Mono {
    /// Samples per second.
    rate: NonZeroU32,
    /// Audio from first to last sample.
    samples: Vec<f32>,
}

impl Mono {
    /// Mono `samples` recorded at `rate` Hz.
    #[must_use]
    pub const fn new(rate: NonZeroU32, samples: Vec<f32>) -> Self {
        Self { rate, samples }
    }

    /// Samples per second.
    #[must_use]
    pub const fn rate(&self) -> NonZeroU32 {
        self.rate
    }

    /// Samples in playback order.
    #[must_use]
    pub fn samples(&self) -> &[f32] {
        &self.samples
    }

    /// Duration in seconds.
    #[must_use]
    #[expect(
        clippy::as_conversions,
        clippy::cast_precision_loss,
        reason = "track lengths in samples are far inside f64's exact integer range"
    )]
    pub fn seconds(&self) -> f64 {
        self.samples.len() as f64 / f64::from(self.rate.get())
    }

    /// Resample this audio to `to` Hz.
    ///
    /// # Errors
    ///
    /// Returns a reason string if the resampler cannot convert between the rates.
    pub fn resampled(&self, to: NonZeroU32) -> Result<Self, String> {
        Ok(Self {
            rate: to,
            samples: resample(&self.samples, self.rate.get(), to.get())?,
        })
    }
}

/// Resample mono `samples` from `from` Hz to `to` Hz using `rubato`'s FFT resampler.
fn resample(samples: &[f32], from: u32, to: u32) -> Result<Vec<f32>, String> {
    if from == to || samples.is_empty() {
        return Ok(samples.to_vec());
    }
    let input = InterleavedOwned::new_from(samples.to_vec(), 1, samples.len())
        .map_err(|why| why.to_string())?;
    let mut resampler = Fft::<f32>::new(
        usize::try_from(from).map_err(|why| why.to_string())?,
        usize::try_from(to).map_err(|why| why.to_string())?,
        1024,
        1,
        FixedSync::Input,
    )
    .map_err(|why| why.to_string())?;
    let output = resampler
        .process_all(&input, samples.len(), None)
        .map_err(|why| why.to_string())?;
    Ok(output.take_data())
}

/// Supported WAV sample encodings.
#[derive(Clone, Copy)]
enum SampleFormat {
    /// Signed 16-bit little-endian integer PCM.
    Pcm16,
    /// Signed 24-bit little-endian integer PCM.
    Pcm24,
    /// 32-bit little-endian IEEE floating point.
    Float32,
}

impl SampleFormat {
    /// Bytes per single channel sample.
    const fn bytes_per_sample(self) -> usize {
        match self {
            Self::Pcm16 => 2,
            Self::Pcm24 => 3,
            Self::Float32 => 4,
        }
    }
}

/// Parsed `fmt ` chunk fields needed to decode sample data.
#[derive(Clone, Copy)]
struct Format {
    /// Sample encoding.
    sample: SampleFormat,
    /// Interleaved channel count (`>= 1`).
    channels: usize,
    /// Sample rate in Hz.
    rate: NonZeroU32,
}

/// Decode a RIFF/WAVE stream (file or piped stdin) into mono `f32` samples.
///
/// Supports 16-bit PCM, 24-bit PCM, and 32-bit IEEE float (including `WAVE_FORMAT_EXTENSIBLE`)
/// with any channel count and streaming `0xFFFF_FFFF` data chunk sizes.
///
/// # Errors
///
/// Returns an explanation when the stream is not a supported WAV file.
#[expect(
    clippy::little_endian_bytes,
    reason = "RIFF/WAVE headers and sample payloads are little-endian by specification"
)]
pub fn read_wav(mut reader: impl Read) -> Result<Mono, String> {
    let mut header = [0_u8; 12];
    reader
        .read_exact(&mut header)
        .map_err(|why| format!("could not read WAV header: {why}"))?;
    if &header[0..4] != b"RIFF" || &header[8..12] != b"WAVE" {
        return Err("audio input is not a RIFF/WAVE stream".to_owned());
    }

    let mut format: Option<Format> = None;
    let mut chunk_head = [0_u8; 8];
    loop {
        if let Err(why) = reader.read_exact(&mut chunk_head) {
            if why.kind() == io::ErrorKind::UnexpectedEof {
                return Err("WAV stream ended before audio data".to_owned());
            }
            return Err(format!("reading WAV chunk header: {why}"));
        }
        let id = [chunk_head[0], chunk_head[1], chunk_head[2], chunk_head[3]];
        let size = u32::from_le_bytes([chunk_head[4], chunk_head[5], chunk_head[6], chunk_head[7]]);
        if &id == b"fmt " {
            format = Some(parse_fmt(&mut reader, size)?);
        } else if &id == b"data" {
            let fmt =
                format.ok_or_else(|| "WAV data chunk appeared before fmt chunk".to_owned())?;
            return decode_data(&mut reader, fmt, size);
        } else {
            let padded = u64::from(size).saturating_add(u64::from(size & 1));
            io::copy(&mut reader.by_ref().take(padded), &mut io::sink())
                .map_err(|why| format!("skipping WAV chunk: {why}"))?;
        }
    }
}

/// Parse a WAV `fmt ` chunk and skip any trailing padding byte.
#[expect(
    clippy::little_endian_bytes,
    reason = "WAV fmt fields are little-endian by specification"
)]
fn parse_fmt(reader: &mut impl Read, size: u32) -> Result<Format, String> {
    if size < 16 {
        return Err(format!("WAV fmt chunk is too short ({size} bytes)"));
    }
    let mut base = [0_u8; 16];
    reader
        .read_exact(&mut base)
        .map_err(|why| format!("reading WAV fmt chunk: {why}"))?;
    let mut tag = u16::from_le_bytes([base[0], base[1]]);
    let channels = usize::from(u16::from_le_bytes([base[2], base[3]]));
    let rate = NonZeroU32::new(u32::from_le_bytes([base[4], base[5], base[6], base[7]]))
        .ok_or_else(|| "WAV sample rate is zero".to_owned())?;
    let bits = u16::from_le_bytes([base[14], base[15]]);
    let extra = size.saturating_sub(16);
    let remaining = if tag == 0xFFFE {
        if extra < 24 {
            return Err("WAV extensible fmt chunk is too short".to_owned());
        }
        let mut ext = [0_u8; 24];
        reader
            .read_exact(&mut ext)
            .map_err(|why| format!("reading WAV extensible fmt chunk: {why}"))?;
        tag = u16::from_le_bytes([ext[8], ext[9]]);
        extra.saturating_sub(24)
    } else {
        extra
    };
    let rest = u64::from(remaining).saturating_add(u64::from(size & 1));
    io::copy(&mut reader.by_ref().take(rest), &mut io::sink())
        .map_err(|why| format!("skipping WAV fmt extension: {why}"))?;
    if channels == 0 {
        return Err("WAV channel count is zero".to_owned());
    }
    let sample = match (tag, bits) {
        (1, 16) => SampleFormat::Pcm16,
        (1, 24) => SampleFormat::Pcm24,
        (3, 32) => SampleFormat::Float32,
        _ => {
            return Err(format!(
                "unsupported WAV format (tag {tag:#x}, {bits}-bit); expected 16/24-bit PCM or 32-bit float"
            ));
        }
    };
    Ok(Format {
        sample,
        channels,
        rate,
    })
}

/// Decode `data` chunk bytes into mono `f32` samples averaged across channels.
#[expect(
    clippy::little_endian_bytes,
    clippy::as_conversions,
    clippy::cast_precision_loss,
    reason = "WAV PCM samples are little-endian and channel counts are small"
)]
fn decode_data(reader: &mut impl Read, fmt: Format, size: u32) -> Result<Mono, String> {
    let mut raw = Vec::new();
    if size == u32::MAX {
        reader
            .read_to_end(&mut raw)
            .map_err(|why| format!("reading streamed WAV data: {why}"))?;
    } else {
        reader
            .take(u64::from(size))
            .read_to_end(&mut raw)
            .map_err(|why| format!("reading WAV data: {why}"))?;
    }
    let sample_bytes = fmt.sample.bytes_per_sample();
    let frame_bytes = sample_bytes
        .checked_mul(fmt.channels)
        .ok_or_else(|| "WAV frame size overflow".to_owned())?;
    let inv_channels = 1.0_f32 / fmt.channels as f32;
    let mut samples = Vec::with_capacity(raw.len().div_euclid(frame_bytes));
    for frame in raw.chunks_exact(frame_bytes) {
        let mut sum = 0.0_f32;
        for sample in frame.chunks_exact(sample_bytes) {
            let value = match (fmt.sample, sample) {
                (SampleFormat::Pcm16, &[b0, b1]) => {
                    f32::from(i16::from_le_bytes([b0, b1])) / 32768.0
                }
                (SampleFormat::Pcm24, &[b0, b1, b2]) => {
                    let extended = i32::from_le_bytes([0, b0, b1, b2]) >> 8;
                    extended as f32 / 8_388_608.0
                }
                (SampleFormat::Float32, &[b0, b1, b2, b3]) => f32::from_le_bytes([b0, b1, b2, b3]),
                _ => 0.0,
            };
            sum += value;
        }
        samples.push(sum * inv_channels);
    }
    Ok(Mono::new(fmt.rate, samples))
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    #[expect(
        clippy::little_endian_bytes,
        reason = "WAV fixtures are little-endian by specification"
    )]
    fn wav_bytes(
        tag: u16,
        channels: u16,
        rate: u32,
        bits: u16,
        data: &[u8],
        streamed: bool,
    ) -> Vec<u8> {
        let block_align = channels.saturating_mul(bits.div_euclid(8));
        let byte_rate = rate.saturating_mul(u32::from(block_align));
        let data_len = if streamed {
            u32::MAX
        } else {
            u32::try_from(data.len()).unwrap()
        };
        let riff_len = if streamed {
            u32::MAX
        } else {
            36_u32.saturating_add(data_len)
        };
        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&riff_len.to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"JUNK");
        out.extend_from_slice(&3_u32.to_le_bytes());
        out.extend_from_slice(&[0, 0, 0, 0]); // 3 bytes + 1 pad byte
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16_u32.to_le_bytes());
        out.extend_from_slice(&tag.to_le_bytes());
        out.extend_from_slice(&channels.to_le_bytes());
        out.extend_from_slice(&rate.to_le_bytes());
        out.extend_from_slice(&byte_rate.to_le_bytes());
        out.extend_from_slice(&block_align.to_le_bytes());
        out.extend_from_slice(&bits.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_len.to_le_bytes());
        out.extend_from_slice(data);
        out
    }

    #[test]
    #[expect(
        clippy::little_endian_bytes,
        reason = "WAV float samples are little-endian"
    )]
    fn decodes_streamed_mono_float32_wav_and_skips_extra_chunks() {
        let input = [0.25_f32, -0.5, 1.0];
        let payload: Vec<u8> = input.iter().flat_map(|s| s.to_le_bytes()).collect();
        let bytes = wav_bytes(3, 1, 22_050, 32, &payload, true);
        let mono = read_wav(Cursor::new(bytes)).unwrap();
        assert_eq!(mono.rate().get(), 22_050);
        assert_eq!(mono.samples(), &input);
    }

    #[test]
    #[expect(
        clippy::little_endian_bytes,
        reason = "WAV PCM16 samples are little-endian"
    )]
    fn downmixes_stereo_pcm16_wav_to_mono() {
        let samples: [i16; 4] = [16_384, -16_384, 16_384, 16_384];
        let payload: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
        let bytes = wav_bytes(1, 2, 44_100, 16, &payload, false);
        let mono = read_wav(Cursor::new(bytes)).unwrap();
        assert_eq!(mono.rate().get(), 44_100);
        assert_eq!(mono.samples().len(), 2);
        assert!(mono.samples()[0].abs() < 1e-6);
        assert!((mono.samples()[1] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn rejects_non_wav_and_unsupported_formats() {
        read_wav(Cursor::new(b"not a wav file")).unwrap_err();
        let bad = wav_bytes(1, 1, 22_050, 8, &[0, 0], false);
        read_wav(Cursor::new(bad)).unwrap_err();
    }
}
