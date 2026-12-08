Separate the vocals from any song, listen with your own mix right in the app, and now **write out the lyrics**.

**Download `VocalSplitter-…-windows-x64.zip` below, unzip it, and run `VocalSplitter.exe`.** It's a single file with nothing to install. It needs 64-bit Windows 10 or 11.

### New in 1.1.0: lyrics
- **Transcribe Lyrics** turns a song's separated vocals into text with OpenAI's Whisper, running on your own PC.
- **Save .txt + .lrc** writes the lyrics as plain text and as a timed `.lrc` file that music players use to show synced lyrics.
- Two **lyrics models**, chosen separately from the separation quality (they only affect the text):
  - **Accurate text (slower)**: Whisper large-v3-turbo, 1.6 GB download (once), about 4 GB of memory.
  - **Fast text (quicker)**: Whisper small, 1 GB download (once), about 1.5 GB of memory. Several times faster, but it mishears more.
- The language is detected automatically, or you can pick it (about 100 languages, including Azerbaijani, Russian and Turkish).
- **Also transcribe the lyrics after separating** does it for every song automatically.
- Command line: `vocal-splitter song.mp3 --lyrics accurate` (or `fast`, plus `--language az` to set the language).

Sung lyrics are harder than speech, so expect some misheard words, especially with fast rap, heavy effects or many backing vocals. Parts where the vocals are silent are skipped, so the model doesn't make up text during instrumental breaks.

### What it does
- Splits songs into **vocals + instrumental**, or into all parts (vocals, drums, bass, other, and with the 6-stem model guitar and piano). It uses the Demucs (HTDemucs) AI model, rewritten in Rust.
- **Built-in player** with a volume slider for each part, for example 20% vocals and 80% instrumental. Presets: Original, Karaoke, Vocals Only and Quiet Vocals.
- **Save Mix** saves exactly what you hear. **Save Stems** saves each part as its own file, in WAV or MP3.
- Reads MP3, WAV, FLAC, OGG and M4A. Drag and drop songs or whole folders.
- Includes a command-line version, `vocal-splitter.exe`.

### Good to know
- On first use, the app downloads the AI models from Hugging Face: 336 MB for Best separation quality, 84 MB for Fast, and the lyrics model the first time you transcribe.
- It runs on the CPU. A 4-minute song takes a few minutes in Best quality, depending on your processor. Lyrics take up to about the length of the song with Accurate text, and a fraction of that with Fast text.
- Windows may show **"Windows protected your PC"** because the app isn't code-signed. Click **More info → Run anyway**.

This app was written with the help of Claude, Anthropic's AI assistant. Its output was checked against the original PyTorch Demucs (they agree to about 125 dB), and its lyrics engine against OpenAI's own Whisper code (same text and timestamps).
