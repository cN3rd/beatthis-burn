//! Tracks the beats of one WAV audio file with the released weights, for checking the network
//! against the reference by hand:
//!
//!     cargo run --release --example track -- final0.ckpt song.wav [logits.f32]
//!
//! With a third path it writes each frame's beat logit there, little-endian, then the downbeat
//! logits.

use std::io::BufReader;
use std::path::Path;
use std::time::Instant;

use beatthis_burn::{Tracker, read_wav};

#[expect(
    clippy::print_stdout,
    clippy::use_debug,
    reason = "this interactive tracker example prints timing and beat results"
)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let (Some(weights), Some(audio)) = (args.get(1), args.get(2)) else {
        return Err("usage: track <final0.ckpt> <song.wav> [logits.f32]".into());
    };
    let mono = read_wav(BufReader::new(std::fs::File::open(audio)?))?;
    let loaded_at = Instant::now();
    let tracker = Tracker::from_checkpoint(Path::new(weights))?;
    println!("loaded in {:.2?}", loaded_at.elapsed());
    let tracked_at = Instant::now();
    let found = tracker.track(&mono)?;
    println!(
        "tracked {:.1} s of audio in {:.2?}",
        mono.seconds(),
        tracked_at.elapsed()
    );
    let first = |times: &[f64], count| times.iter().take(count).copied().collect::<Vec<_>>();
    println!(
        "{} beats, first {:?}",
        found.beats.len(),
        first(&found.beats, 8)
    );
    println!(
        "{} downbeats, first {:?}",
        found.downbeats.len(),
        first(&found.downbeats, 4)
    );
    if let Some(out) = args.get(3) {
        #[expect(
            clippy::little_endian_bytes,
            reason = "the parity fixture reads the logits back as little-endian float32"
        )]
        let bytes: Vec<u8> = found
            .beat_logits
            .iter()
            .chain(&found.downbeat_logits)
            .flat_map(|logit| logit.to_le_bytes())
            .collect();
        std::fs::write(out, bytes)?;
    }
    Ok(())
}
