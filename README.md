# beatthis-cli

Beats and downbeats from audio using [Beat This!](https://github.com/CPJKU/beat_this) (Foscarin,
Schlüter and Widmer, ISMIR 2024), reimplemented in [burn](https://burn.dev) on the CPU (flex
backend) and packaged as a standalone `beatthis-cli` CLI executable and Rust library.

## CLI usage

```bash
beatthis-cli --version
beatthis-cli --weights final0.ckpt --audio song.wav
ffmpeg -i song.ogg -ac 1 -ar 22050 -f wav - | beatthis-cli --weights final0.ckpt --audio -
```

- `--weights <path>`: path to the released Beat This! PyTorch Lightning checkpoint (`final0.ckpt`).
- `--audio <path>`: path to a WAV file (16-bit PCM, 24-bit PCM, or 32-bit IEEE float, any sample
  rate or channel count), or `-` to read a WAV stream from stdin.
- Stdout emits a single JSON line:
  ```json
  {"beats":[0.42,0.88],"downbeats":[0.42]}
  ```
- Errors are written to stderr with a non-zero exit status.

## Weights

The released default checkpoint `final0.ckpt` (81 MB, MIT):

```
https://cloud.cp.jku.at/public.php/dav/files/7ik4RrBKTS273gp/final0.ckpt
```

SHA-256: `8c328b45f59d8dd3dff219253ff6a8d6482be57d0133a29140e2febbf8eb8331`.

## Building & testing

```bash
just ci
just dist
```
