"""Create a randomly initialised HTDemucs in the HuggingFace layout used by
demucs 4.1 (yaml + safetensors with klass/args/kwargs metadata), plus a
reference separation computed with the Python implementation.

usage: python make_test_model.py OUTDIR CONFIG SECONDS [SHIFT]
"""
import json, sys, random
from fractions import Fraction
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import save_file
from demucs.htdemucs import HTDemucs
from demucs.apply import apply_model, BagOfModels

CONFIGS = {
    # Close to the published htdemucs models.
    "real": dict(sources=["drums", "bass", "other", "vocals"], bottom_channels=512, dconv_mode=3,
                 t_layers=5, segment=Fraction(39, 5)),
    # Exercise other code paths: 6 sources, no bottom, scaled emb, cross first,
    # group norms in the transformer, norms in enc/dec layers, encoder-only dconv.
    "alt": dict(sources=["drums", "bass", "other", "vocals", "guitar", "piano"], bottom_channels=0,
                dconv_mode=1, t_layers=4, t_emb="scaled", t_cross_first=True, t_group_norm=1,
                t_norm_in=False, t_norm_in_group=1, norm_starts=2, channels=32, segment=Fraction(39, 5),
                t_norm_first=False),
}

def enc(v):
    if isinstance(v, Fraction):
        return {"_type": "fraction", "numerator": v.numerator, "denominator": v.denominator}
    return v

def main():
    out, cfg_name, seconds = Path(sys.argv[1]), sys.argv[2], float(sys.argv[3])
    shift = int(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4] not in ("", "-") else None
    nmodels = int(sys.argv[5]) if len(sys.argv) > 5 else 1
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    kw = CONFIGS[cfg_name]
    models, sigs = [], []
    for m in range(nmodels):
        model = HTDemucs(**kw).eval()
        with torch.no_grad():
            for name, p in model.named_parameters():
                # random but well scaled weights so every path matters
                if p.dim() >= 2:
                    fan_in = p[0].numel()
                    p.copy_(torch.randn_like(p) / fan_in ** 0.5)
                elif name.endswith("scale"):
                    p.copy_(0.3 + 0.2 * torch.rand_like(p))
                elif "norm" in name and name.endswith("weight"):
                    p.copy_(1 + 0.2 * torch.randn_like(p))
                else:
                    p.copy_(0.1 * torch.randn_like(p))
        sig = f"test{cfg_name}{m}"
        meta = {"klass": "demucs.htdemucs.HTDemucs", "args": "[]",
                "kwargs": json.dumps({k: enc(v) for k, v in kw.items()})}
        save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(out / f"{sig}.safetensors"), metadata=meta)
        models.append(model); sigs.append(sig)
    S = len(kw["sources"])
    weights = [[1.0 if (m == i % nmodels) else 0.0 for i in range(S)] for m in range(nmodels)] if nmodels > 1 else None
    (out / f"{cfg_name}.yaml").write_text(
        "models: [" + ", ".join(f"'{s}'" for s in sigs) + "]\n" +
        (("weights: [\n" + "".join("  [" + ", ".join(f"{w:.0f}." for w in row) + "],\n" for row in weights) + "]\n") if weights else ""))
    bag = BagOfModels(models, weights)

    sr = 44100
    n = int(seconds * sr)
    t = np.arange(n) / sr
    rng = np.random.default_rng(1)
    mix = np.stack([0.3 * np.sin(2 * np.pi * 220 * t) + 0.1 * rng.standard_normal(n),
                    0.2 * np.sin(2 * np.pi * 330 * t + 1) + 0.1 * rng.standard_normal(n)]).astype(np.float32)
    mix.tofile(out / "mix.f32")
    wav = torch.from_numpy(mix)
    ref = wav.mean(0); mean = ref.mean(); std = ref.std() + 1e-8
    if shift is not None:
        random.randint = lambda a, b: shift  # deterministic shift offset
    with torch.no_grad():
        res = apply_model(bag, ((wav - mean) / std)[None], shifts=1 if shift is not None else 0,
                          split=True, overlap=0.25)
    res = res * std + mean
    res[0].numpy().astype(np.float32).tofile(out / "ref.f32")
    print("sources", S, "samples", n)

if __name__ == "__main__":
    main()
