"""Export the HTDemucs network core (everything between the STFT and the iSTFT)
to ONNX, so the app can run it with ONNX Runtime.

    inputs : mag  (1, 2*C, F, T)  complex-as-channels spectrogram of the mix
             mix  (1, C, L)       the mix itself (L = training length)
    outputs: spec (1, S, 2*C, F, T) de-normalised spectrogram per source (before iSTFT)
             wave (1, S, C, L)      time-branch output per source

usage: export_onnx.py MODEL.safetensors OUT.onnx [--check MIX.f32]
"""
import sys, time
import numpy as np, torch
from demucs.hf import load_safetensors_model


ATTN_CHUNK = 512  # query rows per block: keeps the attention matrix small


def chunked_mha(self, query, key, value, key_padding_mask=None, need_weights=True, attn_mask=None,
                average_attn_weights=True, is_causal=False):
    """nn.MultiheadAttention.forward for inference, computing the attention in
    blocks of queries so the exported graph never holds the whole L x L matrix."""
    assert key_padding_mask is None and attn_mask is None
    if not self.batch_first:
        query, key, value = query.transpose(0, 1), key.transpose(0, 1), value.transpose(0, 1)
    E, H = self.embed_dim, self.num_heads
    hd = E // H
    w, b = self.in_proj_weight, self.in_proj_bias
    q = torch.nn.functional.linear(query, w[:E], b[:E])
    k = torch.nn.functional.linear(key, w[E:2 * E], b[E:2 * E])
    v = torch.nn.functional.linear(value, w[2 * E:], b[2 * E:])
    B, Lq, Lk = q.shape[0], q.shape[1], k.shape[1]
    q = q.view(B, Lq, H, hd).transpose(1, 2) * (hd ** -0.5)
    kt = k.view(B, Lk, H, hd).permute(0, 2, 3, 1)
    v = v.view(B, Lk, H, hd).transpose(1, 2)
    outs = [torch.softmax(q[:, :, i:i + ATTN_CHUNK] @ kt, dim=-1) @ v for i in range(0, int(Lq), ATTN_CHUNK)]
    o = torch.cat(outs, dim=2).transpose(1, 2).reshape(B, Lq, E)
    o = self.out_proj(o)
    if not self.batch_first:
        o = o.transpose(0, 1)
    return o, None


torch.nn.MultiheadAttention.forward = chunked_mha


class Core(torch.nn.Module):
    def __init__(self, m, debug=False, norm_inside=True):
        super().__init__()
        self.m = m
        self.debug = debug  # also output the activations after each stage
        # False: inputs come normalised and outputs leave normalised (the app
        # does the mean/std maths; it went wrong on some graphics cards).
        self.norm_inside = norm_inside

    def forward(self, mag, mix):
        m = self.m
        x = mag
        B, C, Fq, T = x.shape
        xt = mix
        dbg = []
        if self.norm_inside:
            mean = x.mean(dim=(1, 2, 3), keepdim=True)
            std = x.std(dim=(1, 2, 3), keepdim=True)
            x = (x - mean) / (1e-5 + std)
            meant = xt.mean(dim=(1, 2), keepdim=True)
            stdt = xt.std(dim=(1, 2), keepdim=True)
            xt = (xt - meant) / (1e-5 + stdt)
        if self.debug:
            e0, t0 = m.encoder[0], m.tencoder[0]
            c = e0.conv(x)
            g = torch.nn.functional.gelu(e0.norm1(c))
            b_, c_, f_, t_ = g.shape
            d = e0.dconv(g.permute(0, 2, 1, 3).reshape(-1, c_, t_)).view(b_, f_, c_, t_).permute(0, 2, 1, 3)
            dbg += [x, xt, c, g, d, t0.conv(xt)]
        saved, saved_t, lengths, lengths_t = [], [], [], []
        for idx, encode in enumerate(m.encoder):
            lengths.append(x.shape[-1])
            inject = None
            if idx < len(m.tencoder):
                lengths_t.append(xt.shape[-1])
                tenc = m.tencoder[idx]
                xt = tenc(xt)
                if not tenc.empty:
                    saved_t.append(xt)
                else:
                    inject = xt
            x = encode(x, inject)
            if idx == 0 and m.freq_emb is not None:
                frs = torch.arange(x.shape[-2])
                emb = m.freq_emb(frs).t()[None, :, :, None].expand_as(x)
                x = x + m.freq_emb_scale * emb
            saved.append(x)
            dbg += [x, xt]
        if m.crosstransformer:
            if m.bottom_channels:
                b, c, f, t = x.shape
                x = x.reshape(b, c, f * t)
                x = m.channel_upsampler(x)
                x = x.reshape(b, -1, f, t)
                xt = m.channel_upsampler_t(xt)
            x, xt = m.crosstransformer(x, xt)
            dbg += [x, xt]
            if m.bottom_channels:
                b, c, f, t = x.shape
                x = x.reshape(b, c, f * t)
                x = m.channel_downsampler(x)
                x = x.reshape(b, -1, f, t)
                xt = m.channel_downsampler_t(xt)
        for idx, decode in enumerate(m.decoder):
            skip = saved.pop(-1)
            x, pre = decode(x, skip, lengths.pop(-1))
            offset = m.depth - len(m.tdecoder)
            if idx >= offset:
                tdec = m.tdecoder[idx - offset]
                length_t = lengths_t.pop(-1)
                if tdec.empty:
                    pre = pre[:, :, 0]
                    xt, _ = tdec(pre, None, length_t)
                else:
                    skip = saved_t.pop(-1)
                    xt, _ = tdec(xt, skip, length_t)
            dbg += [x, xt]
        S = len(m.sources)
        x = x.view(B, S, -1, Fq, T)
        xt = xt.view(B, S, -1, mix.shape[-1])
        if self.norm_inside:
            x = x * std[:, None] + mean[:, None]
            xt = xt * stdt[:, None] + meant[:, None]
        if self.debug:
            return (x, xt, *dbg)
        return x, xt


def debug_names(m):
    d = len(m.encoder)
    return (["norm", "norm_t", "enc0_conv", "enc0_gelu", "enc0_dconv", "tenc0_conv"] + [f"{b}{i}" for i in range(d) for b in ("enc", "tenc")] + ["tr", "tr_t"]
            + [f"{b}{i}" for i in range(d) for b in ("dec", "tdec")])


def main():
    src, out = sys.argv[1], sys.argv[2]
    torch.backends.mha.set_fastpath_enabled(False)
    m = load_safetensors_model(src).eval()
    L = int(m.segment * m.samplerate)
    torch.manual_seed(0)
    if "--check" in sys.argv:
        raw = np.fromfile(sys.argv[sys.argv.index("--check") + 1], np.float32).reshape(2, -1)
        mix = torch.from_numpy(raw[:, :L].copy())[None]
    else:
        mix = torch.randn(1, m.audio_channels, L) * 0.1
    z = m._spec(mix)
    mag = m._magnitude(z)
    core = Core(m).eval()
    with torch.no_grad():
        ref = core(mag, mix)
        full = m(mix)
        # sanity: core + mask/iSTFT reproduces the full model
        x = m._ispec(m._mask(z, ref[0]), L)
        err = (x + ref[1] - full).abs().max().item()
        print(f"core vs full model: max err {err:.2e}")
        torch.onnx.export(core, (mag, mix), out, input_names=["mag", "mix"], output_names=["spec", "wave"],
                          opset_version=17, dynamo=False, do_constant_folding=False)
    print("exported", out)
    import onnxruntime as ort
    so = ort.SessionOptions()
    sess = ort.InferenceSession(out, so, providers=["CPUExecutionProvider"])
    feeds = {"mag": mag.numpy(), "mix": mix.numpy()}
    t = time.time(); o = sess.run(None, feeds); t1 = time.time() - t
    for name, a, b in zip(["spec", "wave"], o, ref):
        b = b.numpy()
        snr = 10 * np.log10((b ** 2).sum() / max(((a - b) ** 2).sum(), 1e-30))
        print(f"onnx {name}: SNR vs torch {snr:.1f} dB")
    ts = []
    for _ in range(3):
        t = time.time(); sess.run(None, feeds); ts.append(time.time() - t)
    print(f"onnxruntime CPU: first {t1:.2f}s, then {min(ts):.2f}s per segment ({L / m.samplerate:.1f}s audio)")
    with torch.no_grad():
        ts = []
        for _ in range(3):
            t = time.time(); core(mag, mix); ts.append(time.time() - t)
    print(f"pytorch CPU: {min(ts):.2f}s per segment, threads={torch.get_num_threads()}")


if __name__ == "__main__":
    main()
