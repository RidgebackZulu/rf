# 5-cxr-ofdm-grok.py  —  FINAL, BULLET-PROOF VERSION
import numpy as np, soundfile as sf
from numpy.fft import ifft, fft

FS = 8000
N = 8
CP_LEN = 1
CARRIERS = [1,2,3,4,5]
GUARD = np.zeros(int(0.25*FS))          # 2000 zeros
SYM = N + CP_LEN                        # 9 samples

# -------------------------------------------------
def text_to_bits(s): 
    return ''.join(f'{ord(c):07b}' for c in s)

def bits_to_text(b):
    return ''.join(chr(int(b[i:i+7],2)) for i in range(0,len(b),7))

def make_symbol(bits):                  # bits = '01001'
    X = np.zeros(N, complex)
    for k,b in zip(CARRIERS, bits):
        X[k] = 1 if b=='0' else -1      # 0 → +1, 1 → –1
    x = ifft(X).real
    return np.r_[x[-CP_LEN:], x]

def make_preamble():
    X = np.zeros(N, complex)
    X[1::2] =  1
    X[2::2] = -1
    half = ifft(X).real
    full = np.tile(half, 2)
    return np.r_[full[-CP_LEN:], full]  # 17 samples

# -------------------------------------------------
def modulate(msg):
    bits = text_to_bits(msg)
    pad = (-len(bits)) % 5
    bits += '0'*pad
    syms = [bits[i:i+5] for i in range(0,len(bits),5)]

    pre  = make_preamble()
    data = np.concatenate([make_symbol(s) for s in syms])
    tx   = np.concatenate([GUARD, pre, data])
    tx  /= np.abs(tx).max() + 1e-12
    sf.write("tx_ofdm5.wav", tx, FS)

    print(f"✅ TX | '{msg}' → {len(syms)} sym, {len(bits)} bits (pad {pad})")
    return pad

# -------------------------------------------------
def sc_sync(y):
    M = N
    d = np.arange(len(y)-2*M)
    a = y[d[:,None] + np.arange(M)]
    b = y[d[:,None] + M + np.arange(M)]
    P = (a*b).sum(1)
    R = (b*b).sum(1) + 1e-12
    return int((P*P/R).argmax()) + CP_LEN

def demodulate(pad):
    y,_ = sf.read("tx_ofdm5.wav")
    if y.ndim>1: y = y.mean(1)

    peak = sc_sync(y)
    print(f"🔍 Peak = {peak}")

    y = y[peak + 2*N:]                     # first DATA symbol
    bits = ''
    for i in range(len(y)//SYM):
        sym = y[i*SYM : (i+1)*SYM][CP_LEN:CP_LEN+N]
        X = fft(sym)
        X *= np.exp(-1j * np.angle(X[1]))  # rotate by pilot
        bits += ''.join('0' if X[k].real>0 else '1' for k in CARRIERS)

    bits = bits[:-pad] if pad else bits
    txt = bits_to_text(bits)
    print(f"📶 RX → '{txt}'")
    return txt

# -------------------------------------------------
if __name__ == "__main__":
    msg = input("Enter message: ").strip() or "c"
    pad = modulate(msg)
    demodulate(pad)