"""Write assets/htdemucs-{4,6}.onnx.z: the HTDemucs network core as ONNX graphs
WITHOUT weights (zlib-compressed). The app adds the weights from the downloaded
safetensors at load time (initializer names = "m." + state-dict key).

usage: make_onnx_templates.py HTDEMUCS.safetensors HTDEMUCS_6S.safetensors OUT_DIR
"""
import sys, zlib, io
import onnx, torch
from demucs.hf import load_safetensors_model
from export_onnx import Core, debug_names

torch.backends.mha.set_fastpath_enabled(False)
jobs = [(sys.argv[1], False), (sys.argv[2], False), (sys.argv[1], True)]
for src, debug in jobs:
    m = load_safetensors_model(src).eval()
    L = int(m.segment * m.samplerate)
    mix = torch.randn(1, m.audio_channels, L) * 0.1
    mag = m._magnitude(m._spec(mix))
    if not debug:  # the app passes normalised inputs
        mag = (mag - mag.mean()) / (1e-5 + mag.std())
        mix = (mix - mix.mean()) / (1e-5 + mix.std())
    buf = io.BytesIO()
    with torch.no_grad():
        outs = ["spec", "wave"] + (debug_names(m) if debug else [])
        torch.onnx.export(Core(m, debug, norm_inside=debug).eval(), (mag, mix), buf, input_names=["mag", "mix"], output_names=outs,
                          opset_version=17, dynamo=False, do_constant_folding=False)
    g = onnx.load_from_string(buf.getvalue())
    names = {i.name for i in g.graph.initializer}
    keys = {"m." + k for k in m.state_dict().keys()}
    assert names <= keys, sorted(names - keys)[:5]
    del g.graph.initializer[:]
    out = f"{sys.argv[3]}/htdemucs-{len(m.sources)}{'-debug' if debug else ''}.onnx.z"
    data = zlib.compress(g.SerializeToString(), 9)
    open(out, "wb").write(data)
    print(out, len(data), "bytes;", outs[2:], len(names), "weights; input", list(mag.shape), list(mix.shape))
