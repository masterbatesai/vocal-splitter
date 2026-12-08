//! Whisper's multilingual tokenizer: the byte-level BPE vocabulary is built in
//! (from openai-whisper's `multilingual.tiktoken`, MIT licence), and the special
//! tokens follow it in a fixed order that depends only on the number of languages.

use super::consts::LANGUAGES;

static VOCAB: &[u8] = include_bytes!("../../assets/whisper-multilingual-vocab.bin");

pub const N_TEXT_TOKENS: u32 = 50257;
/// encode(" ")
pub const BLANK: u32 = 220;
const N_TIMESTAMPS: u32 = 1501;

pub struct Tokenizer {
    bytes: Vec<Vec<u8>>,
    pub n_languages: usize,
    pub eot: u32,
    pub sot: u32,
    pub translate: u32,
    pub transcribe: u32,
    pub sot_lm: u32,
    pub sot_prev: u32,
    pub no_speech: u32,
    pub no_timestamps: u32,
    pub timestamp_begin: u32,
}

impl Tokenizer {
    /// `vocab_size` from the model config tells how many language tokens there are
    /// (99 before large-v3, 100 since).
    pub fn new(vocab_size: usize) -> anyhow::Result<Self> {
        let mut bytes = Vec::with_capacity(N_TEXT_TOKENS as usize);
        let mut i = 0;
        while i < VOCAB.len() {
            let n = VOCAB[i] as usize;
            bytes.push(VOCAB[i + 1..i + 1 + n].to_vec());
            i += 1 + n;
        }
        assert_eq!(bytes.len(), N_TEXT_TOKENS as usize);
        let fixed = N_TEXT_TOKENS as usize + 2 + 6 + N_TIMESTAMPS as usize;
        let n_languages = vocab_size
            .checked_sub(fixed)
            .filter(|&n| n > 0 && n <= LANGUAGES.len())
            .ok_or_else(|| anyhow::anyhow!("unsupported Whisper model (vocabulary of {vocab_size} tokens)"))?;
        let eot = N_TEXT_TOKENS;
        let sot = eot + 1;
        let translate = sot + 1 + n_languages as u32;
        Ok(Self {
            bytes,
            n_languages,
            eot,
            sot,
            translate,
            transcribe: translate + 1,
            sot_lm: translate + 2,
            sot_prev: translate + 3,
            no_speech: translate + 4,
            no_timestamps: translate + 5,
            timestamp_begin: translate + 6,
        })
    }

    pub fn language_token(&self, code: &str) -> Option<u32> {
        LANGUAGES[..self.n_languages].iter().position(|l| l.0 == code).map(|i| self.sot + 1 + i as u32)
    }

    pub fn language_tokens(&self) -> std::ops::Range<u32> {
        self.sot + 1..self.sot + 1 + self.n_languages as u32
    }

    pub fn language_code(&self, token: u32) -> Option<&'static str> {
        let r = self.language_tokens();
        r.contains(&token).then(|| LANGUAGES[(token - r.start) as usize].0)
    }

    /// Text of the given tokens; special and timestamp tokens are skipped.
    pub fn decode(&self, tokens: &[u32]) -> String {
        let mut b = Vec::new();
        for &t in tokens {
            if t < N_TEXT_TOKENS {
                b.extend_from_slice(&self.bytes[t as usize]);
            }
        }
        String::from_utf8_lossy(&b).into_owned()
    }
}
