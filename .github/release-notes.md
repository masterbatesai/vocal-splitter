Separate the vocals from any song, listen with your own mix right in the app, and now **write out the lyrics**.

**Download `VocalSplitter-…-windows-x64.zip` below, unzip it, and run `VocalSplitter.exe`.** It's a single file with nothing to install. It needs 64-bit Windows 10 or 11.

### New in 1.1.1
- **Fewer missed lyrics.** Sung parts over loud music were sometimes taken for "no speech" and a whole 30-second stretch was skipped, and the model sometimes stopped early in a stretch. Now the separated vocals decide whether someone is singing, and any singing still without lyrics at the end gets a second look.
- Repeated choruses no longer look like the model being stuck in a loop.
- Two lines sung together are split onto their own lines (better for .lrc).
- Removes lines the model makes up, like "Субтитры сделал DimaTorzok" or "Thanks for watching!", which it learned from video subtitles.
- The command-line tool is now called `vocal-splitter-cli.exe`, so it's easier to tell apart from the app.
- **Delete downloaded models:** About → **Delete Models...** frees the space the AI models use (up to about 3 GB), for example before you remove the app.
- Asks before quitting when a job is running or separated songs haven't been saved.
- Long song names no longer push buttons off the window.
- A smaller, one-line logo, and once songs are separated the player moves up under the buttons while the settings fold into a **Settings** section at the bottom.
- The Status box says what went wrong (for example "check your internet connection") instead of only "see the log".
- On small screens (768p laptops), the window now fits above the taskbar.
- Screen readers (Narrator, NVDA) can now read the app.

### New in 1.1.0: lyrics
- **Transcribe Lyrics** turns a song's separated vocals into text with OpenAI's Whisper, running on your own PC.
- **Save .txt + .lrc** writes the lyrics as plain text and as a timed `.lrc` file that music players use to show synced lyrics.
- Two **lyrics models**, chosen separately from the separation quality (they only affect the text):
  - **Accurate text (slower)**: Whisper large-v3-turbo, 1.6 GB download (once), about 4 GB of memory.
  - **Fast text (quicker)**: Whisper small, 1 GB download (once), about 1.5 GB of memory. Several times faster, but it mishears more.
- The language is detected automatically, or you can pick it (about 100 languages, including Azerbaijani, Russian and Turkish).
- **Also transcribe the lyrics after separating** does it for every song automatically.
- Command line: `vocal-splitter-cli song.mp3 --lyrics accurate` (or `fast`, plus `--language az` to set the language).

Sung lyrics are harder than speech, so expect some misheard words, especially with fast rap, heavy effects or many backing vocals. Parts where the vocals are silent are skipped, so the model doesn't make up text during instrumental breaks.

### What it does
- Splits songs into **vocals + instrumental**, or into all parts (vocals, drums, bass, other, and with the 6-stem model guitar and piano). It uses the Demucs (HTDemucs) AI model, rewritten in Rust.
- **Built-in player** with a volume slider for each part, for example 20% vocals and 80% instrumental. Presets: Original, Karaoke, Vocals Only and Quiet Vocals.
- **Save Mix** saves exactly what you hear. **Save Stems** saves each part as its own file, in WAV or MP3.
- Reads MP3, WAV, FLAC, OGG and M4A. Drag and drop songs or whole folders.
- Includes a command-line version, `vocal-splitter-cli.exe`, for scripts and batches (most people only need `VocalSplitter.exe`).

### Good to know
- On first use, the app downloads the AI models from Hugging Face: 336 MB for Best separation quality, 84 MB for Fast, and the lyrics model the first time you transcribe.
- It runs on the CPU. A 4-minute song takes a few minutes in Best quality, depending on your processor. Lyrics take up to about the length of the song with Accurate text, and a fraction of that with Fast text.
- Windows may show **"Windows protected your PC"** because the app isn't code-signed. Click **More info → Run anyway**.

This app was written with the help of Claude, Anthropic's AI assistant. Its output was checked against the original PyTorch Demucs (they agree to about 125 dB), and its lyrics engine against OpenAI's own Whisper code (same text and timestamps).
