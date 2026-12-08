"""Transcribe with openai-whisper using HuggingFace-layout weights (greedy, no prompt),
to compare with `whisper_run --plain`.  usage: whisper_openai_run.py MODEL_DIR AUDIO16K.wav [LANG]"""
import torch, numpy as np, whisper, sys, json
from safetensors.torch import load_file
from whisper.model import ModelDimensions, Whisper
src = sys.argv[1]; cfg = json.load(open(src+'/config.json'))
sd = load_file(src+'/model.safetensors')
dims = ModelDimensions(n_mels=cfg['num_mel_bins'], n_audio_ctx=cfg['max_source_positions'], n_audio_state=cfg['d_model'],
    n_audio_head=cfg['encoder_attention_heads'], n_audio_layer=cfg['encoder_layers'], n_vocab=cfg['vocab_size'],
    n_text_ctx=cfg['max_target_positions'], n_text_state=cfg['d_model'], n_text_head=cfg['decoder_attention_heads'], n_text_layer=cfg['decoder_layers'])
m = Whisper(dims)
params = m.state_dict()  # shares storage with the model
loaded = set()
for k in list(sd.keys()):
    v = sd.pop(k)
    k2 = k.replace('model.', '', 1)
    if 'embed_positions' in k2 and k2.startswith('encoder'): continue
    k2 = (k2.replace('decoder.embed_tokens', 'decoder.token_embedding').replace('decoder.embed_positions.weight', 'decoder.positional_embedding')
          .replace('.layers.', '.blocks.').replace('self_attn_layer_norm', 'attn_ln').replace('encoder_attn_layer_norm', 'cross_attn_ln')
          .replace('final_layer_norm', 'mlp_ln').replace('encoder_attn.', 'cross_attn.').replace('self_attn.', 'attn.')
          .replace('q_proj', 'query').replace('k_proj', 'key').replace('v_proj', 'value').replace('out_proj', 'out')
          .replace('fc1', 'mlp.0').replace('fc2', 'mlp.2').replace('encoder.layer_norm', 'encoder.ln_post').replace('decoder.layer_norm', 'decoder.ln'))
    with torch.no_grad():
        params[k2].copy_(v.float())
    loaded.add(k2)
missing = set(params) - loaded - {'encoder.positional_embedding'}
assert not missing, missing
m.eval()
import soundfile
audio, sr = soundfile.read(sys.argv[2], dtype='float32'); assert sr == 16000
lang = sys.argv[3] if len(sys.argv) > 3 else None
r = whisper.transcribe(m, audio, temperature=0.0, condition_on_previous_text=False, language=lang, fp16=False, verbose=None)
print('language', r['language'])
for s in r['segments']:
    print('SEG %.2f %.2f %s' % (s['start'], s['end'], s['text'].strip()))
    print('  tokens', [t for t in s['tokens']])
