"""Random-weight Whisper (HuggingFace layout) + PyTorch reference outputs for
examples/whisper_check.rs and examples/whisper_run.rs. Run it in an empty folder."""
import torch, numpy as np, json, sys, whisper
from transformers import WhisperConfig, WhisperForConditionalGeneration
torch.manual_seed(0)
cfg = WhisperConfig(vocab_size=51866, num_mel_bins=128, d_model=64, encoder_layers=2, encoder_attention_heads=4,
    decoder_layers=2, decoder_attention_heads=4, encoder_ffn_dim=256, decoder_ffn_dim=256,
    max_source_positions=1500, max_target_positions=448)
m = WhisperForConditionalGeneration(cfg).eval()
# make weights larger so errors show up
with torch.no_grad():
    for n,p in m.named_parameters():
        if 'layer_norm' not in n and 'embed_positions' not in n: p.mul_(3.0)
m.save_pretrained('tiny16', safe_serialization=True)
m.half().save_pretrained('tiny16_fp16', safe_serialization=True); m.float()
# audio: 47 s of a chirp + noise
sr=16000; t=np.arange(int(47.3*sr))/sr
rng=np.random.default_rng(1)
audio=(0.3*np.sin(2*np.pi*(200+300*t)*t)*(t%3<2) + 0.02*rng.standard_normal(len(t))).astype(np.float32)
audio.tofile('audio.f32')
import soundfile; soundfile.write('audio16.wav', audio, sr, subtype='FLOAT')
mel = whisper.log_mel_spectrogram(torch.from_numpy(audio), 128, padding=whisper.audio.N_SAMPLES).numpy()
mel.astype(np.float32).tofile('mel.f32'); print('mel', mel.shape)
f = np.load(whisper.__path__[0]+'/assets/mel_filters.npz')
f['mel_80'].astype(np.float32).tofile('filt80.f32'); f['mel_128'].astype(np.float32).tofile('filt128.f32')
seek=1234
win = torch.from_numpy(mel[:, seek:seek+3000].copy())[None]
with torch.no_grad():
    enc = m.model.encoder(win).last_hidden_state
    toks = torch.tensor([[50258, 50259+3, 50360, 50365+17, 1200, 300, 50365+40, 5000]])
    dec = m(encoder_outputs=(enc,), decoder_input_ids=toks).logits
enc.numpy().astype(np.float32).tofile('enc.f32'); dec[0].numpy().astype(np.float32).tofile('dec.f32')
print('enc', enc.shape, 'dec', dec.shape, float(enc.abs().max()), float(dec.abs().max()))
