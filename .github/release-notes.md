**Download `VocalSplitter-…-windows-x64.zip` below, unzip it, and run `VocalSplitter.exe`.** Keep the `.dll` files next to it. It needs 64-bit Windows 10 or 11.

### New in 1.3.0: much faster separation
- Separation can now run on the **graphics card** (DirectML, most NVIDIA, AMD and Intel graphics) or on the processor with **ONNX Runtime**. On an RTX 3060 Ti the graphics card was **about 11× faster** than before; on the processor ONNX Runtime is about 1.5–2× faster. The result is the same.
- New **Run On** setting: **Auto** (graphics card if it works, otherwise the processor), **Graphics card**, **Processor**, or **Processor (built-in)**. The log says which one ran.
- **Safe on any graphics card:** the first time it's used, the app checks a test piece against the processor and tries a few DirectML settings until one matches. If none does, or the graphics card fails on a song, it uses the processor instead.
- **Progress on the taskbar:** the taskbar button fills with a progress bar, and the window title shows the percentage.
- **`engine-test.bat`**: double-click it (or drop a song on it) to time each engine on your PC.
- Smoother while separating: the processor engine leaves one core free.
- Fixed: the Azerbaijani "ə" looked too big and bold in the log.
- Nothing extra to download: the app reuses the same AI model files. ONNX Runtime uses more memory: up to about 3.5 GB while separating.
- Command line: `--engine auto|gpu|cpu|builtin` and `--bench`.

### Earlier
- **1.2.0:** GigaAM, a third lyrics model (21 languages, fewer mistakes in Russian and Azerbaijani).
- **1.1.1:** fewer missed lyrics, **About → Delete Models...**, smaller logo, `vocal-splitter-cli.exe`.
- **1.1.0:** lyrics with OpenAI's Whisper, saved as `.txt` and timed `.lrc`.

### Good to know
- On first use, the app downloads the AI models from Hugging Face: 336 MB for Best separation quality, 84 MB for Fast, and the lyrics model the first time you transcribe.
- Windows may show **"Windows protected your PC"** because the app isn't code-signed. Click **More info → Run anyway**.

This app was written with the help of Claude, Anthropic's AI assistant. Every engine was checked against the original PyTorch Demucs.
