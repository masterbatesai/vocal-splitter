**Test version.** This is a pre-release to try the new faster engines. Version 1.2.0 stays the latest stable release.

**Download `VocalSplitter-…-windows-x64.zip` below, unzip it, and run `VocalSplitter.exe`.** Keep the `.dll` files next to it. It needs 64-bit Windows 10 or 11.

### New in 1.3.0-beta.5
- **Graphics card, next attempt:** on the RTX 3060 Ti, DirectML computed some layers wrongly with its default settings. The first time the graphics card is used, the app now tries up to five DirectML settings (with and without NVIDIA's own fast routines, with and without layer fusing, with ONNX Runtime's optimisations off) and keeps the first one that matches the processor. If none does, it uses the processor. The log says which setting is in use.
- **`engine-test.bat`** shows which setting was picked, and compares every step of the model and the speed for each setting.

### New in 1.3.0-beta.4
- **Graphics card fix attempt:** on an NVIDIA RTX 3060 Ti the graphics card was 13x faster but gave a wrong result from the very first step. The step that scales the sound to a standard level now runs in the app instead of on the graphics card.
- **Self-test:** the first time the app uses the graphics card, it checks one test piece against the processor. If they differ, it uses the processor instead, so a graphics card that gets it wrong can no longer spoil a song.
- **`engine-test.bat`** checks more steps inside the model, with each of ONNX Runtime's optimisation levels, in case the graphics card is still wrong.

### New in 1.3.0-beta.3
- **Progress outside the window:** the taskbar button fills with a progress bar while separating or writing out lyrics, and the window title shows the percentage (so it's also in the taskbar preview).
- **Fixed: "ə" in the log** looked too big and bold. Letters the log font lacks now come from a regular-weight font.

### New in 1.3.0-beta.2
- **Fixed: silent songs on Auto.** If the graphics card gives a broken or silent result, the app now notices, separates that song again on the processor, and stays on the processor for the rest of the batch. The log says when this happens.
- **Smoother while separating:** the processor engine leaves one core free and no longer keeps every core busy while waiting, so the player and the window stay responsive.
- **`engine-test.bat`** now lists your graphics card, flags a wrong result, and checks each stage of the model on the graphics card to find where it goes wrong. Please share what it prints.

### New in 1.3.0-beta.1: faster separation
- Separation can now run on **ONNX Runtime**, on the graphics card (DirectML) or on the processor. On the processor it was **about 2× faster** than the built-in engine in our tests (a 3:46 song: 3:25 instead of 6:29 on 2 cores), with the same result.
- New **Run On** setting: **Auto** (graphics card if it works, otherwise the processor), **Graphics card**, **Processor**, or **Processor (built-in)**. The log says which one ran. If the graphics card fails on a song, the app finishes it on the processor.
- **`engine-test.bat`**: double-click it to time each engine on your PC (or drop a song on it). Please share the numbers it prints.
- Nothing extra to download: the app reuses the same AI model files.
- ONNX Runtime uses more memory: up to about 3.5 GB while separating, versus under 2 GB for the built-in engine.
- Command line: `--engine auto|gpu|cpu|builtin` and `--bench`.

### Earlier
- **1.2.0:** GigaAM, a third lyrics model (21 languages, fewer mistakes in Russian and Azerbaijani).
- **1.1.1:** fewer missed lyrics, **About → Delete Models...**, smaller logo, `vocal-splitter-cli.exe`.
- **1.1.0:** lyrics with OpenAI's Whisper, saved as `.txt` and timed `.lrc`.

### Good to know
- On first use, the app downloads the AI models from Hugging Face: 336 MB for Best separation quality, 84 MB for Fast, and the lyrics model the first time you transcribe.
- Windows may show **"Windows protected your PC"** because the app isn't code-signed. Click **More info → Run anyway**.

This app was written with the help of Claude, Anthropic's AI assistant. Every engine was checked against the original PyTorch Demucs.
