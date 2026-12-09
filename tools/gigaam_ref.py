"""Reference outputs from the official GigaAM Multilingual v2 (PyTorch, transformers<5)
for examples/gigaam_check.rs.  usage: gigaam_ref.py VOCALS.wav OUT_DIR  (uses 19.6 s from 24 s in)"""
import torch, numpy as np, soundfile as sf, scipy.signal as ss, json, sys, os
src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
from transformers import AutoModel
torch.manual_seed(0)
m = AutoModel.from_pretrained("ai-sage/GigaAM-Multilingual-v2", revision="rnnt", trust_remote_code=True, language="auto", device="cpu", fp16_encoder=False).eval()
g = m.model
a, sr = sf.read(src)
assert sr == 44100
a = a.mean(1); a = ss.resample_poly(a, 160, 441).astype(np.float32)
x = a[int(24.0*16000):int(43.6*16000)].copy()
x.tofile(os.path.join(out, 'audio.f32'))
wav = torch.from_numpy(x)[None]; L = torch.tensor([x.shape[0]])
with torch.inference_mode():
    feats, fl = g.preprocessor(wav, L)
    feats.numpy().astype(np.float32).tofile(os.path.join(out, 'feats.f32'))
    print('feats', feats.shape, fl)
    for lang in ['az', 'auto']:
        enc, el = g.forward(wav, L, language=lang)
        enc.numpy().astype(np.float32).tofile(os.path.join(out, f'enc_{lang}.f32'))
        print(lang, 'enc', enc.shape, el)
        res = g.decodings['e2e'].decode(g.heads['e2e'], enc, el)
        text, toks, frames = res[0]
        json.dump({'text': text, 'tokens': toks, 'frames': frames}, open(os.path.join(out, f'dec_{lang}.json'),'w'), ensure_ascii=False)
        print(text)
