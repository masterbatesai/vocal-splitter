import sys, numpy as np
a = np.fromfile(sys.argv[1], np.float32); b = np.fromfile(sys.argv[2], np.float32)
S = int(sys.argv[3]); a = a.reshape(S, 2, -1); b = b.reshape(S, 2, -1)
for s in range(S):
    err = np.abs(a[s] - b[s]).max(); scale = np.abs(a[s]).max()
    snr = 10 * np.log10((a[s] ** 2).sum() / max(((a[s] - b[s]) ** 2).sum(), 1e-30))
    print(f"source {s}: max|ref|={scale:.4f} max err={err:.2e}  SNR={snr:.1f} dB")
