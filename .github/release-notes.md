Separate the vocals from any song, listen with your own mix right in the app, and write out the lyrics.

**Download `VocalSplitter-…-windows-x64.zip` below, unzip it, and run `VocalSplitter.exe`.** It's a single file with nothing to install. It needs 64-bit Windows 10 or 11.

### New in 1.2.0: GigaAM
- **GigaAM**, a third lyrics model next to the two Whisper ones. GigaAM Multilingual v2 by Sber covers 21 languages: Russian, English, Azerbaijani, Kazakh, Kyrgyz, Uzbek, Turkmen, Tatar, Bashkir, Tajik, Belarusian, Georgian, Armenian, German, French, Spanish, Italian, Dutch, Polish, Portuguese and Romanian.
- In our tests on real songs it made clearly fewer mistakes than Whisper in Russian and Azerbaijani, and it was 2–4× faster than Accurate text.
- It picks the language once per song (or use **Lyrics Language**), and times each word, so the `.lrc` lines follow the singing closely.
- 1.6 GB download (once), about 3.5 GB of memory.
- Whisper fixes: no more "Thank you." made up over a long instrumental part, and no more duplicated lines.
- Command line: `vocal-splitter-cli song.mp3 --lyrics gigaam`.

### Earlier
- **1.1.1:** fewer missed lyrics, repeated choruses kept, made-up subtitle credits removed; **About → Delete Models...** to free the space the AI models use; asks before quitting with unsaved work; smaller logo, and the player moves up once songs are separated; clearer error messages; fits small screens; screen reader support; the command-line tool is now `vocal-splitter-cli.exe`.
- **1.1.0:** lyrics with OpenAI's Whisper (**Accurate text** and **Fast text**), saved as `.txt` and timed `.lrc`.

### What it does
- Splits songs into **vocals + instrumental**, or into all parts (vocals, drums, bass, other, and with the 6-stem model guitar and piano). It uses the Demucs (HTDemucs) AI model, rewritten in Rust.
- **Built-in player** with a volume slider for each part, for example 20% vocals and 80% instrumental. Presets: Original, Karaoke, Vocals Only and Quiet Vocals.
- **Save Mix** saves exactly what you hear. **Save Stems** saves each part as its own file, in WAV or MP3.
- **Lyrics:** turns the separated vocals into text and a timed `.lrc` file, with Whisper (about 100 languages) or GigaAM (21 languages). The lyrics model only affects the text, not the separation.
- Reads MP3, WAV, FLAC, OGG and M4A. Drag and drop songs or whole folders.
- Includes a command-line version, `vocal-splitter-cli.exe`, for scripts and batches (most people only need `VocalSplitter.exe`).

### Good to know
- On first use, the app downloads the AI models from Hugging Face: 336 MB for Best separation quality, 84 MB for Fast, and the lyrics model the first time you transcribe.
- It runs on the CPU. A 4-minute song takes a few minutes in Best quality, depending on your processor. Lyrics take up to about the length of the song with Accurate text, and a fraction of that with Fast text or GigaAM.
- Sung lyrics are harder than speech, so expect some misheard words, especially with fast rap, heavy effects or many backing vocals.
- Windows may show **"Windows protected your PC"** because the app isn't code-signed. Click **More info → Run anyway**.

This app was written with the help of Claude, Anthropic's AI assistant. Its output was checked against the original PyTorch Demucs (they agree to about 125 dB), and its lyrics engines against OpenAI's Whisper code and Sber's GigaAM code (same text and timestamps).
