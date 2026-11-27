# Vocal Splitter (Rust)

A single-file app that separates the vocals from any song, using the
**Demucs** AI model (HTDemucs) re-implemented in Rust. No Python, nothing to
install once it's built. You get two files for each song: the **vocals** and
the **instrumental**. It can also split all the stems: drums, bass, other, and,
with the 6-stem model, guitar and piano.

The Rust code produces the same output as the original PyTorch Demucs: the
test suite compares them, and they agree to about 125 dB (the level of float32
rounding).

> This project was written with **Claude**, Anthropic's AI assistant. The
> PyTorch comparison is described under *Checking it against PyTorch* below.

## Download

Get the latest `VocalSplitter.exe` for Windows 10/11 from the
[Releases page](https://github.com/masterbatesai/vocal-splitter/releases/latest). It's a single
file: unzip it and run it. Or build it yourself:

## Build it (Windows)

1. Install Rust from <https://rustup.rs> (run `rustup-init.exe`). If it offers to install
   the Visual Studio C++ build tools, say yes. They are needed to build programs on Windows.
2. Double-click **`build.bat`**. The first build takes about 5–10 minutes.
3. The app is **`dist\VocalSplitter.exe`**. It's one file, so move it anywhere you like.

The `.exe` runs on any 64-bit Windows 10 or 11 PC, so you can share it as a single file.
`build.bat fast` builds a slightly faster version tuned to *your* processor. Don't
share that one, because it may not start on other PCs.

### Sharing the .exe

- Windows shows "Windows protected your PC" for programs without a paid code-signing
  certificate. Click **More info**, then **Run anyway**.
- Windows 7 and 8.1 are not supported. Rust programs need Windows 10 or newer.
- If the window can't open, the app shows a message explaining why and saves it to
  `%LOCALAPPDATA%\VocalSplitter\error.log`. It tries OpenGL first, then Direct3D.

On macOS/Linux, run `cargo build --release`; the app is `target/release/VocalSplitter`.
Linux also needs the ALSA development package for audio playback (`sudo apt install libasound2-dev`).

## Use it

Open `VocalSplitter.exe`, drag songs or folders into the window, and click **Separate vocals**.

### Listening in the app

Each separated song appears under **Listen**. Press **Play** (or the space bar) and use the
sliders to set the volume of each part, for example **Vocals 20%** and **Instrumental 80%**. The
change is instant while the song plays. Presets: *Original*, *Karaoke (no vocals)*, *Vocals only*
and *Quiet vocals*. The app remembers your slider settings.

- **Save this mix...** saves one file that sounds exactly like what you hear.
- **Save stems** saves each part as its own file into the *Save to* folder.
- **Also save the separated parts automatically** writes the files right after separating, as
  in the first version.

Songs you listen to are kept in memory, about 40 MB per part for a 4-minute song.
**Remove** frees a song's memory.

| Setting | What it does |
|---|---|
| **Quality: Best** (`htdemucs_ft`) | Cleanest vocals. Runs 4 specialised models (336 MB download, once). |
| **Quality: Fast** (`htdemucs`) | One model, about 4× quicker (84 MB). |
| **Quality: 6 stems** (`htdemucs_6s`) | Also splits guitar and piano (55 MB). |
| **Faster: instrumental = song minus vocals** | With *Best*, only runs the vocals model: about 4× faster. Any vocal the model misses stays in the instrumental. |
| **Format** | 24-bit WAV or 320 kbps MP3 |

Saved files go to `Music\Vocal Splitter\<song name>\`. The AI models download from
huggingface.co the first time each quality is used. They're stored in
`%LOCALAPPDATA%\VocalSplitter\models`.

Input formats: MP3, WAV, FLAC, OGG/Vorbis, M4A/AAC, ALAC, AIFF and more. No FFmpeg is needed.

### Speed

It runs on the CPU and uses all cores. In testing it was roughly 2× slower than PyTorch on the same
CPU, mainly because Intel MKL's matrix maths is more tuned than the pure-Rust
`gemm` crate. It has **no GPU support**, so if you have an NVIDIA card, the
Python version with CUDA is much faster. For speed, use *Fast*, or *Best* together
with the "song minus vocals" option.

## Command line

```
vocal-splitter song.mp3                        # vocals + instrumental, best quality, WAV
vocal-splitter "C:\Music\Album" -o out --mp3   # whole folder, MP3 output
vocal-splitter song.mp3 -m htdemucs --minus    # quickest
vocal-splitter song.mp3 --stems -m htdemucs_6s # 6 stems
vocal-splitter --help
```

## How it's built

| File | What it is |
|---|---|
| `src/htdemucs.rs` | The HTDemucs model: frequency + time U-Nets, joined by a cross-domain transformer |
| `src/transformer.rs` | Self- and cross-attention layers (fused, cache-blocked attention) |
| `src/nn.rs`, `src/ops.rs` | Encoder/decoder layers and parallel CPU kernels (im2col convolutions, GroupNorm, GELU, softmax) |
| `src/spec.rs` | STFT / iSTFT matching `torch.stft` exactly |
| `src/apply.rs` | Bag of models, random shifts and overlapping segments (port of `demucs.apply`) |
| `src/hub.rs` | Loading `.safetensors` models and downloading them from Hugging Face |
| `src/audio.rs` | Decoding (symphonia), resampling (rubato), WAV/MP3 writing |
| `src/player.rs` | In-app playback with live per-part volume (cpal) |
| `src/bin/gui/main.rs`, `src/bin/cli.rs` | The app window (egui) and the command-line tool |
| `src/bin/gui/theme.rs`, `src/logo.rs` | The retro look: steel-bordered black fields, segmented progress strip, and the halftone chrome logo (drawn by code at the window's exact pixel size) |

Matrix products use candle / gemm. Everything else is plain Rust with rayon.

### Checking it against PyTorch

You need Python with `demucs>=4.1`:

```
python tools/make_test_model.py t real 20           # random-weight model + PyTorch reference
cargo run --release --example parity -- t real t/mix.f32 t/rust.f32 2
python tools/compare.py t/ref.f32 t/rust.f32 4      # prints SNR per source (expect ~125 dB)
```

The logo font is **Russo One** by Jovanny Lemonad, under the SIL Open Font License
(`assets/RussoOne-OFL.txt`). On Windows the interface uses Tahoma Bold from your system.

Demucs is by Alexandre Défossez / Meta AI (MIT licence). The model weights are
downloaded from <https://huggingface.co/adefossez>.
