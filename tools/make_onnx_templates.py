"""Write assets/htdemucs-{4,6}.onnx.z: the HTDemucs network core as ONNX graphs
WITHOUT weights (zlib-compressed). The app adds the weights from the downloaded
safetensors at load time (initializer names = "m." + state-dict key).

usage: make_onnx_templates.py HTDEMUCS.safetensors HTDEMUCS_6S.safetensors OUT_DIR
"""
import sys, zlib, io
import onnx, torch
from demucs.hf import load_safetensors_model
from export_onnx import Core

torch.backends.mha.set_fastpath_enabled(False)
for src in sys.argv[1:3]:
    m = load_safetensors_model(src).eval()
    L = int(m.segment * m.samplerate)
    mix = torch.randn(1, m.audio_channels, L) * 0.1
    mag = m._magnitude(m._spec(mix))
    buf = io.BytesIO()
    with torch.no_grad():
        torch.onnx.export(Core(m).eval(), (mag, mix), buf, input_names=["mag", "mix"], output_names=["spec", "wave"],
                          opset_version=17, dynamo=False, do_constant_folding=False)
    g = onnx.load_from_string(buf.getvalue())
    names = {i.name for i in g.graph.initializer}
    keys = {"m." + k for k in m.state_dict().keys()}
    assert names <= keys, sorted(names - keys)[:5]
    del g.graph.initializer[:]
    out = f"{sys.argv[3]}/htdemucs-{len(m.sources)}.onnx.z"
    data = zlib.compress(g.SerializeToString(), 9)
    open(out, "wb").write(data)
    print(out, len(data), "bytes;", len(names), "weights; input", list(mag.shape), list(mix.shape))
