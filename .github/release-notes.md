Separate the vocals from any song, then listen with your own mix, right in the app.

**Download `VocalSplitter-…-windows-x64.zip` below, unzip it, and run `VocalSplitter.exe`.** It's a single file with nothing to install. It needs 64-bit Windows 10 or 11.

### What it does
- Splits songs into **vocals + instrumental**, or into all parts (vocals, drums, bass, other, and with the 6-stem model guitar and piano). It uses the Demucs (HTDemucs) AI model, rewritten in Rust.
- **Built-in player** with a volume slider for each part, for example 20% vocals and 80% instrumental. Presets: Original, Karaoke, Vocals Only and Quiet Vocals.
- **Save Mix** saves exactly what you hear. **Save Stems** saves each part as its own file, in WAV or MP3.
- Reads MP3, WAV, FLAC, OGG and M4A. Drag and drop songs or whole folders.
- Includes a command-line version, `vocal-splitter.exe`.

### Good to know
- On first use, the app downloads the AI model from Hugging Face: 336 MB for Best quality, 84 MB for Fast.
- It runs on the CPU. A 4-minute song takes a few minutes in Best quality, depending on your processor.
- Windows may show **"Windows protected your PC"** because the app isn't code-signed. Click **More info → Run anyway**.

This app was written with the help of Claude, Anthropic's AI assistant. Its output was checked against the original PyTorch Demucs, and the two agree to about 125 dB.
