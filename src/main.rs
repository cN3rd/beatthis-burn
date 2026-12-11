//! Standalone Beat This! beat tracker CLI.
//!
//! Usage:
//! - `beatthis-cli --version`
//! - `beatthis-cli --weights <checkpoint> --audio <wav-or-dash>`

use std::ffi::OsString;
use std::io::{self, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use beatthis_cli::{Mono, Tracker, read_wav};
use serde::Serialize;

/// Usage summary printed for `--help` and argument errors.
const USAGE: &str = "usage: beatthis-cli --weights <checkpoint> --audio <wav-or-dash>";

/// Parsed command-line action.
#[derive(Debug, PartialEq, Eq)]
enum Command {
    /// Print the binary name and version and exit.
    Version,
    /// Print usage help and exit.
    Help,
    /// Track beats in `audio` using `weights`.
    Track {
        /// Path to the Beat This! Lightning checkpoint (`final0.ckpt`).
        weights: PathBuf,
        /// Path to the song audio file.
        audio: PathBuf,
    },
}

/// JSON payload emitted to stdout on success.
#[derive(Serialize)]
struct BeatsOutput<'a> {
    /// Beat positions in seconds.
    beats: &'a [f64],
    /// Downbeat positions in seconds.
    downbeats: &'a [f64],
}

/// Parse command-line arguments (excluding `argv[0]`).
fn parse_args(args: impl IntoIterator<Item = OsString>) -> Result<Command, String> {
    let mut iter = args.into_iter();
    let mut weights = None;
    let mut audio = None;
    while let Some(arg) = iter.next() {
        match arg.to_str() {
            Some("--version" | "-V") => return Ok(Command::Version),
            Some("--help" | "-h") => return Ok(Command::Help),
            Some("--weights") => {
                let value = iter
                    .next()
                    .ok_or_else(|| "missing value after --weights".to_owned())?;
                weights = Some(PathBuf::from(value));
            }
            Some("--audio") => {
                let value = iter
                    .next()
                    .ok_or_else(|| "missing value after --audio".to_owned())?;
                audio = Some(PathBuf::from(value));
            }
            _ => {
                return Err(format!(
                    "unexpected argument: {}\n{USAGE}",
                    arg.to_string_lossy()
                ));
            }
        }
    }
    let Some(weights) = weights else {
        return Err(format!("missing --weights\n{USAGE}"));
    };
    let Some(audio) = audio else {
        return Err(format!("missing --audio\n{USAGE}"));
    };
    Ok(Command::Track { weights, audio })
}

/// Write tracked beats as one JSON line to `out`.
fn write_beats(out: &mut impl Write, beats: &[f64], downbeats: &[f64]) -> io::Result<()> {
    serde_json::to_writer(&mut *out, &BeatsOutput { beats, downbeats })
        .map_err(io::Error::other)?;
    writeln!(out)?;
    out.flush()
}

/// Load WAV audio from `audio` (or stdin when `audio` is `-`).
fn load_audio(audio: &Path) -> Result<Mono, String> {
    if audio == Path::new("-") {
        read_wav(BufReader::new(io::stdin().lock()))
    } else {
        let file =
            std::fs::File::open(audio).map_err(|why| format!("{}: {why}", audio.display()))?;
        read_wav(BufReader::new(file)).map_err(|why| format!("{}: {why}", audio.display()))
    }
}

/// Decode `audio`, run Beat This! with `weights`, and write JSON beats to `out`.
fn run_track(weights: &Path, audio: &Path, out: &mut impl Write) -> Result<(), String> {
    let mono = load_audio(audio)?;
    let tracker =
        Tracker::from_checkpoint(weights).map_err(|why| format!("{}: {why}", weights.display()))?;
    let found = tracker.track(&mono).map_err(|why| why.to_string())?;
    write_beats(out, &found.beats, &found.downbeats).map_err(|why| why.to_string())
}

fn main() -> ExitCode {
    let mut stdout = io::stdout().lock();
    let mut stderr = io::stderr().lock();
    let result = match parse_args(std::env::args_os().skip(1)) {
        Ok(Command::Version) => writeln!(stdout, "beatthis-cli {}", env!("CARGO_PKG_VERSION"))
            .map_err(|why| why.to_string()),
        Ok(Command::Help) => writeln!(stdout, "{USAGE}").map_err(|why| why.to_string()),
        Ok(Command::Track { weights, audio }) => run_track(&weights, &audio, &mut stdout),
        Err(why) => Err(why),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(why) => {
            drop(writeln!(stderr, "{why}"));
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(list: &[&str]) -> Vec<OsString> {
        list.iter().map(OsString::from).collect()
    }

    #[test]
    fn parses_version_and_help_flags() {
        assert_eq!(parse_args(args(&["--version"])), Ok(Command::Version));
        assert_eq!(parse_args(args(&["-V"])), Ok(Command::Version));
        assert_eq!(parse_args(args(&["--help"])), Ok(Command::Help));
        assert_eq!(parse_args(args(&["-h"])), Ok(Command::Help));
    }

    #[test]
    fn parses_weights_and_audio_in_either_order() {
        assert_eq!(
            parse_args(args(&["--weights", "final0.ckpt", "--audio", "song.ogg"])),
            Ok(Command::Track {
                weights: PathBuf::from("final0.ckpt"),
                audio: PathBuf::from("song.ogg"),
            })
        );
        assert_eq!(
            parse_args(args(&["--audio", "song.ogg", "--weights", "final0.ckpt"])),
            Ok(Command::Track {
                weights: PathBuf::from("final0.ckpt"),
                audio: PathBuf::from("song.ogg"),
            })
        );
    }

    #[test]
    fn rejects_missing_or_unknown_arguments() {
        parse_args(args(&[])).unwrap_err();
        parse_args(args(&["--weights", "final0.ckpt"])).unwrap_err();
        parse_args(args(&["--audio", "song.ogg"])).unwrap_err();
        parse_args(args(&["--weights"])).unwrap_err();
        parse_args(args(&[
            "--weights",
            "final0.ckpt",
            "--audio",
            "song.ogg",
            "--unknown",
        ]))
        .unwrap_err();
    }

    #[test]
    fn writes_beats_and_downbeats_as_one_json_line() {
        let mut buf = Vec::new();
        write_beats(&mut buf, &[0.5, 1.0, 1.5], &[0.5]).unwrap();
        let line = String::from_utf8(buf).unwrap();
        assert!(line.ends_with('\n'));
        assert_eq!(line.lines().count(), 1);
        let parsed: serde_json::Value = serde_json::from_str(&line).unwrap();
        assert_eq!(
            parsed,
            serde_json::json!({ "beats": [0.5, 1.0, 1.5], "downbeats": [0.5] })
        );
    }
}
