# Vocal Splitter (Rust)

A single-file app that separates the vocals from any song, using the
**Demucs** AI model (HTDemucs) re-implemented in Rust. No Python, nothing to
install once it's built. You get two files for each song: the **vocals** and
the **instrumental**. It can also split all the stems: drums, bass, other, and,
with the 6-stem model, guitar and piano. It can also write out the **lyrics** from
the separated vocals, as plain text and as a timed `.lrc` file, with OpenAI's **Whisper**.

The Rust code produces the same output as the original PyTorch Demucs: the
test suite compares them, and they agree to about 125 dB (the level of float32
rounding).

> This project was written with **Claude**, Anthropic's AI assistant. The
> PyTorch comparison is described under *Checking it against PyTorch* below.

## Download

Get the latest zip for Windows 10/11 from the
[Releases page](https://github.com/masterbatesai/vocal-splitter/releases/latest), unzip it and
run `VocalSplitter.exe`. Keep the `.dll` files next to it: they are ONNX Runtime and DirectML,
which let it use the graphics card. Without them it still works, on its slower built-in engine.
Or build it yourself:

## Build it (Windows)

1. Install Rust from <https://rustup.rs> (run `rustup-init.exe`). If it offers to install
   the Visual Studio C++ build tools, say yes. They are needed to build programs on Windows.
2. Double-click **`build.bat`**. The first build takes about 5–10 minutes.
3. The app is **`dist\VocalSplitter.exe`**. It runs on its built-in engine; for the faster
   engines, copy the `.dll` files from a release zip next to it.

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

Open `VocalSplitter.exe`, drag songs or folders into the window, and click **Separate**.

### Listening in the app

Each separated song appears under **Now Playing**, right below the buttons; the settings then
fold into a **Settings** section at the bottom of the window. Press **Play** (or the space bar) and use the
sliders to set the volume of each part, for example **Vocals 20%** and **Instrumental 80%**. The
change is instant while the song plays. Presets: *Original*, *Karaoke (no vocals)*, *Vocals only*
and *Quiet vocals*. The app remembers your slider settings.

- **Save this mix...** saves one file that sounds exactly like what you hear.
- **Save stems** saves each part as its own file into the *Save to* folder.
- **Also save the separated parts automatically** writes the files right after separating, as
  in the first version.

Songs you listen to are kept in memory, about 40 MB per part for a 4-minute song.
**Remove** frees a song's memory.

### Lyrics (text + .lrc)

Under **Lyrics**, click **Transcribe Lyrics** to turn the song's separated vocals into text.
The text appears in the app, and **Save .txt + .lrc** writes two files into the song's folder:

- `<song> (Lyrics).txt`: the lyrics, with a blank line between verses.
- `<song>.lrc`: the same lines with timestamps (`[01:23.45]`), so music players that support
  synced lyrics show each line as it's sung. Put it next to the song with the same name.

Tick **Also transcribe the lyrics after separating** to do it for every song automatically.
With *Also save the separated parts automatically* on, the two files are saved too.

The **Lyrics Model** setting only changes the text. It has nothing to do with how well the
vocals are separated, which is set by **Separation Quality**:

| Lyrics model | What it is |
|---|---|
| **Accurate text (slower)** | Whisper large-v3-turbo: the fewest misheard words. 1.6 GB download (once), about 4 GB of memory. |
| **Fast text (quicker)** | Whisper small: several times faster, but mishears more. 1 GB download (once), about 1.5 GB of memory. |
| **GigaAM** | GigaAM Multilingual v2 by Sber: 21 languages (Russian, English, Azerbaijani, Kazakh, Kyrgyz, Uzbek, Turkmen, Tatar, Bashkir, Tajik, Belarusian, Georgian, Armenian, German, French, Spanish, Italian, Dutch, Polish, Portuguese, Romanian). In our tests it made clearly fewer mistakes than Whisper in Russian and Azerbaijani songs, and was 2–4× faster than Accurate. 1.6 GB download (once), about 3.5 GB of memory. |

**Lyrics Language** is detected automatically; choose it yourself if the detection is wrong.
Sung lyrics are harder than speech, so expect some misheard words, especially with fast rap,
heavy effects or many backing vocals. The separated vocals tell the app where someone is
singing: silent parts are skipped, which stops the model from making up text during
instrumental breaks, and singing that still has no lyrics after the first pass is checked again. Lines it's known to invent, like
subtitle credits ("Субтитры сделал DimaTorzok") or "Thanks for watching!", are removed too.
With Whisper, English, Russian and Turkish work well and Azerbaijani has more mistakes; for
Russian and Azerbaijani, GigaAM is the better choice. GigaAM's automatic language choice is
made once per song: it tries the likely languages on the part with the most singing and keeps
the one it's most sure about.

| Setting | What it does |
|---|---|
| **Separation Quality: Best** (`htdemucs_ft`) | Cleanest vocals. Runs 4 specialised models (336 MB download, once). |
| **Separation Quality: Fast** (`htdemucs`) | One model, about 4× quicker (84 MB). |
| **Separation Quality: 6 stems** (`htdemucs_6s`) | Also splits guitar and piano (55 MB). |
| **Faster: instrumental = song minus vocals** | With *Best*, only runs the vocals model: about 4× faster. Any vocal the model misses stays in the instrumental. |
| **Format** | 24-bit WAV or 320 kbps MP3 |

Saved files go to `Music\Vocal Splitter\<song name>\`. The AI models download from
huggingface.co the first time each quality is used. They're stored in
`%LOCALAPPDATA%\VocalSplitter\models`.

Input formats: MP3, WAV, FLAC, OGG/Vorbis, M4A/AAC, ALAC, AIFF and more. No FFmpeg is needed.

### Removing the app

Vocal Splitter doesn't install anything. To remove it completely:

1. Open **About** and click **Delete Models...** to delete the downloaded AI models
   (up to about 3 GB with both lyrics models). They're in `%LOCALAPPDATA%\VocalSplitter\models`.
2. Delete the folder you unzipped (the `.exe` files, the `.dll` files and `licenses`).
3. Optionally delete its settings in `%APPDATA%\VocalSplitter`.

Songs you saved stay in `Music\Vocal Splitter`.

### Speed

**Run On** picks the engine that separates the songs:

| Run On | What it uses |
|---|---|
| **Auto** (default) | The graphics card if it works on this PC, otherwise the processor. |
| **Graphics card** | ONNX Runtime with DirectML. Works with most NVIDIA, AMD and Intel graphics on Windows 10/11. |
| **Processor** | ONNX Runtime on the processor. About 1.5–2× faster than the built-in engine. |
| **Processor (built-in)** | The app's own Rust engine. Slowest, but needs no `.dll` files. |

On an RTX 3060 Ti the graphics card took 0.26 s per 7.8-second piece of music: about 11× the
built-in engine, and over 6× ONNX Runtime on a 12-thread processor.

The first time the graphics card is used, the app checks a test piece against the processor.
DirectML computed some layers wrongly on that card unless its layer fusing was off, so the app
tries a few DirectML settings and keeps the first one that matches; if none does, it uses the
processor. All engines give the same result (checked to 80+ dB). To see the numbers for your PC,
double-click **`engine-test.bat`** in the zip folder: it times each engine on a short piece of
music and prints the numbers. The log in the app says which engine ran.

ONNX Runtime uses more memory than the built-in engine, up to about 3.5 GB while separating.
For more speed, use *Fast*, or *Best* together with the "song minus vocals" option.

## Command line

`vocal-splitter-cli.exe` is the same engine without a window, for scripts and batches.
Run it from a terminal:

```
vocal-splitter-cli song.mp3                        # vocals + instrumental, best quality, WAV
vocal-splitter-cli "C:\Music\Album" -o out --mp3   # whole folder, MP3 output
vocal-splitter-cli song.mp3 -m htdemucs --minus    # quickest
vocal-splitter-cli song.mp3 --stems -m htdemucs_6s # 6 stems
vocal-splitter-cli song.mp3 --lyrics accurate      # also write the lyrics (.txt + .lrc)
vocal-splitter-cli song.mp3 --lyrics fast --language az
vocal-splitter-cli song.mp3 --lyrics gigaam --language ru
vocal-splitter-cli song.mp3 --engine cpu          # auto (default), gpu, cpu or builtin
vocal-splitter-cli --bench song.mp3                # time each engine on 7.8 s of the song
vocal-splitter-cli --delete-models                 # delete the downloaded AI models
vocal-splitter-cli --help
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
| `src/lyrics/gigaam.rs` | GigaAM Multilingual v2 rewritten in Rust: log-mel features, the Zapformer encoder (convolution front end, RoPE attention, language conditioning) and greedy RNN-T decoding with word times |
| `src/lyrics/` | Whisper lyrics transcription: log-mel spectrogram, the encoder/decoder with a key/value cache, the tokenizer, and the decoding loop of openai-whisper's `transcribe()` (timestamps, temperature fallback), plus skipping silent vocals and writing `.txt`/`.lrc` |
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

For the lyrics engine you need `openai-whisper` and `transformers`:

```
mkdir w && cd w && python ../tools/whisper_ref.py && cd ..   # random-weight Whisper + PyTorch reference
cargo run --release --example whisper_check -- w w/tiny16_fp16  # mel, encoder, decoder (expect ~125 dB)
cargo run --release --example whisper_run -- w/tiny16 w/audio16.wav es --plain | grep SEG > rust.txt
python tools/whisper_openai_run.py w/tiny16 w/audio16.wav es | grep SEG > openai.txt  # same as openai-whisper
```

GigaAM is checked against the official model (needs `transformers<5`, `hydra-core`,
`omegaconf`, `sentencepiece`; downloads it from Hugging Face):

```
python tools/gigaam_ref.py "song (Vocals).wav" g                 # 44.1 kHz vocals from the app
cargo run --release --example gigaam_check -- g <GigaAM model folder>  # same tokens and word times
```

The logo font is **Russo One** by Jovanny Lemonad, under the SIL Open Font License
(`assets/RussoOne-OFL.txt`). On Windows the interface uses Tahoma Bold from your system.

Demucs is by Alexandre Défossez / Meta AI (MIT licence). The model weights are
downloaded from <https://huggingface.co/adefossez>. Whisper is by OpenAI (MIT licence); its
weights are downloaded from <https://huggingface.co/openai>, and its tokenizer vocabulary is
built into the app (`assets/whisper-multilingual-vocab.bin`, from openai-whisper). GigaAM is by
Sber / SaluteDevices (MIT licence); its weights are downloaded from
<https://huggingface.co/ai-sage/GigaAM-Multilingual-v2>.
