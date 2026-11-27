import sys, numpy as np, torch
from demucs.hf import load_safetensors_model
m = load_safetensors_model(sys.argv[1]).eval()
L = m.valid_length(1) if False else int(m.segment * m.samplerate)
mix = np.fromfile(sys.argv[2], np.float32).reshape(2, -1)[:, :L].copy()
mix.tofile(sys.argv[3] + "/seg.f32")
d = sys.argv[3]
def save(name, t): t.detach().float().numpy().astype(np.float32).tofile(f"{d}/py_{name}.f32")
for i, e in enumerate(m.encoder): e.register_forward_hook(lambda mod, inp, out, i=i: save(f"enc{i}_raw", out))
for i, e in enumerate(m.tencoder): e.register_forward_hook(lambda mod, inp, out, i=i: save(f"tenc{i}", out))
for i, e in enumerate(m.decoder): e.register_forward_hook(lambda mod, inp, out, i=i: save(f"dec{i}", out[0]))
for i, e in enumerate(m.tdecoder): e.register_forward_hook(lambda mod, inp, out, i=i: save(f"tdec{i}", out[0]))
def tr_hook(mod, inp, out):
    save("pre_tr", inp[0]); save("pre_tr_t", inp[1]); save("post_tr", out[0]); save("post_tr_t", out[1])
m.crosstransformer.register_forward_hook(tr_hook)
with torch.no_grad():
    out = m(torch.from_numpy(mix)[None])
out[0].numpy().astype(np.float32).tofile(f"{d}/py_out.f32")
