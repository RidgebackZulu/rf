import numpy as np
import soundfile as sf
from numpy.fft import ifft, fft

FS = 8000
BAUD = 31.25
N = 8
CP_RATIO = 1/8
CP_LEN = int(N * CP_RATIO)        # 1-sample CP (small, fine for demo)
CARRIERS = [1, 2, 3, 4, 5]

# ------------------- helpers -------------------
def text_to_bits(s): return ''.join(format(ord(c), '07b') for c in s)
def bits_to_text(b): return ''.join(chr(int(''.join(b[i:i+7]), 2))
                                   for i in range(0, len(b) - 6, 7))

def make_symbol(bits):
    X = np.zeros(N, dtype=complex)
    for k, b in zip(CARRIERS, bits):
        X[k] = 1 if b == '1' else -1
    x = np.real(ifft(X))
    cp = x[-CP_LEN:]
    return np.concatenate([cp, x])

# ------------------- preamble -------------------
def make_preamble():
    # identical halves in time -> Schmidl-Cox correlation
    X = np.zeros(N, dtype=complex)
    X[CARRIERS] = [1, -1, 1, -1, 1]
    x = ifft(X)
    half = np.concatenate([x, x])  # duplicate
    cp = half[-CP_LEN:]
    return np.real(np.concatenate([cp, half]))

# ------------------- modulation -------------------
def modulate(msg, fname="tx_ofdm5.wav"):
    bits = list(text_to_bits(msg))
    pad = (-len(bits)) % len(CARRIERS)
    bits += ['0'] * pad
    symbols = [bits[i:i + len(CARRIERS)] for i in range(0, len(bits), len(CARRIERS))]

    pre = make_preamble()
    data = np.concatenate([make_symbol(s) for s in symbols])
    guard = np.zeros(int(0.25 * FS))
    out = np.concatenate([guard, pre, data])
    out /= np.max(np.abs(out))
    sf.write(fname, out, FS)
    print(f"✅ wrote {fname}  symbols={len(symbols)}  bits={len(bits)}")
    return out

# ------------------- Schmidl-Cox sync -------------------
def schmidl_cox_sync(sig, M):
    L = len(sig)
    valid = L - 2*M
    P = np.zeros(valid, dtype=complex)
    R = np.zeros(valid)
    for d in range(valid):                     # <-- fixed loop bound
        a = sig[d:d+M]
        b = sig[d+M:d+2*M]
        P[d] = np.sum(a * np.conj(b))
        R[d] = np.sum(np.abs(b)**2)
    metric = np.abs(P)**2 / (R**2 + 1e-12)
    return int(np.argmax(metric))

# ------------------- demodulation -------------------
def demodulate(fname="tx_ofdm5.wav"):
    y, fs = sf.read(fname)
    if y.ndim > 1:
        y = y[:, 0]

    # --- coarse sync ---
    start = schmidl_cox_sync(y, N)
    start += 2 * N + CP_LEN            # skip full preamble
    print(f"🔍 sync start {start}")

    frame_len = N + CP_LEN
    y = y[start:]
    nframes = len(y) // frame_len
    bits = []

    for i in range(nframes):
        seg = y[i*frame_len + CP_LEN:(i+1)*frame_len]
        if len(seg) < N:
            break
        X = fft(seg[:N])
        # simple phase correction using first carrier as pilot
        phi = np.angle(X[CARRIERS[0]])
        X *= np.exp(-1j * phi)
        for k in CARRIERS:
            bits.append('1' if np.real(X[k]) > 0 else '0')

    txt = bits_to_text(bits)
    print(f"✅ decoded text: {txt!r}")
    return txt

# ------------------- run -------------------
if __name__ == "__main__":
    m = input("Enter message: ")
    modulate(m)
    demodulate()
