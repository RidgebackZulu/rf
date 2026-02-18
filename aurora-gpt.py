#!/usr/bin/env python3
import numpy as np
import soundfile as sf
from scipy.signal import butter, lfilter, chirp
import math

# ============================================================
# Aurora-GPT v6 — Bin-aligned, framed, CRC-checked, auto-sync
# ============================================================

FS          = 8000
BAUD        = 62.5
SYM_SAMPLES = int(round(FS / BAUD))     # 256
BIN_HZ      = FS / SYM_SAMPLES          # 31.25 Hz
FREQ_BASE   = 1500.0                    # 48×31.25 → bin-aligned
TONE_STEP   = 62.5                    # 31.25 Hz spacing
N_TONES     = 8                         # ≈ 220 Hz span
SYNC_LEN    = 256                       # chirp preamble length
GUARD_SYMS  = 1
MESSAGE     = "cq cq cq de 12345"
# ============================================================

# ---------------- Utility helpers ----------------
def crc8(data: bytes, poly=0x07, init=0x00) -> int:
    c = init
    for b in data:
        c ^= b
        for _ in range(8):
            c = ((c << 1) & 0xFF) ^ (poly if (c & 0x80) else 0)
    return c

def bytes_to_bits_big(b: bytes) -> np.ndarray:
    return np.unpackbits(np.frombuffer(b, dtype=np.uint8), bitorder="big")

def bits_to_bytes_big(bits: np.ndarray) -> bytes:
    if len(bits) % 8:
        bits = np.pad(bits, (0, 8 - (len(bits) % 8)))
    pkt = np.packbits(bits, bitorder="big")
    return pkt.tobytes()

def butter_bandpass(low, high, fs, order=4):
    nyq = 0.5 * fs
    b, a = butter(order, [low/nyq, high/nyq], btype="band")
    return b, a

def bandpass(x, low, high):
    b, a = butter_bandpass(low, high, FS)
    return lfilter(b, a, x)

def raised_cosine_window(n: int) -> np.ndarray:
    t = np.arange(n)
    return 0.5 - 0.5 * np.cos(2*np.pi*(t/(n-1)))

# ---------------- FEC ----------------
def fec_encode(bits: np.ndarray) -> np.ndarray:
    return np.repeat(bits, 3)

def fec_decode(bits: np.ndarray) -> np.ndarray:
    L = (len(bits) // 3) * 3
    b = bits[:L].reshape(-1, 3)
    return (np.sum(b, axis=1) >= 2).astype(np.uint8)

# ---------------- Framing ----------------
def build_payload(message: str) -> bytes:
    msg_bytes = message.encode("ascii")
    length = len(msg_bytes)
    header = length.to_bytes(2, "big")
    body = header + msg_bytes
    c = bytes([crc8(body)])
    return body + c

# ---------------- 3-bit symbol mapping ----------------
def bits_to_syms_3bit(bits: np.ndarray) -> np.ndarray:
    pad = (-len(bits)) % 3
    if pad: bits = np.pad(bits, (0, pad))
    g = bits.reshape(-1, 3)
    return (g[:, 0] << 2) | (g[:, 1] << 1) | g[:, 2]

def syms_to_bits_3bit(syms: np.ndarray) -> np.ndarray:
    out = []
    for k in syms:
        out.extend([(k >> 2) & 1, (k >> 1) & 1, k & 1])
    return np.array(out, dtype=np.uint8)

# ---------------- Goertzel detector ----------------
class GoertzelBank:
    def __init__(self, fs, N, freqs):
        self.N = N
        self.ks = [round(N * f / fs) for f in freqs]
        self.coeffs = [2 * math.cos(2 * math.pi * k / N) for k in self.ks]

    def mags(self, x):
        out = []
        for coeff in self.coeffs:
            s0 = s1 = s2 = 0.0
            for n in x:
                s0 = n + coeff * s1 - s2
                s2, s1 = s1, s0
            power = s1*s1 + s2*s2 - coeff*s1*s2
            out.append(math.sqrt(max(power, 0.0)))
        return out

# ---------------- Modulator ----------------
def modulate(message: str, outfile="aurora_tx.wav"):
    payload = build_payload(message)
    bits = bytes_to_bits_big(payload)
    bits_fec = fec_encode(bits)
    syms = bits_to_syms_3bit(bits_fec)

    w = raised_cosine_window(SYM_SAMPLES)
    t = np.arange(SYM_SAMPLES) / FS
    freqs = [FREQ_BASE + k * TONE_STEP for k in range(N_TONES)]
    tone_bank = [np.sin(2 * np.pi * f * t) * w for f in freqs]
    signal = np.concatenate([tone_bank[s] for s in syms])

    pre_t = np.arange(SYNC_LEN) / FS
    up = chirp(pre_t, f0=FREQ_BASE-100, f1=FREQ_BASE+300, t1=SYNC_LEN/FS, method="linear")
    dn = chirp(pre_t, f0=FREQ_BASE+300, f1=FREQ_BASE-100, t1=SYNC_LEN/FS, method="linear")
    sync = up + dn
    guard = np.zeros(GUARD_SYMS * SYM_SAMPLES)

    tx = np.concatenate([sync, guard, signal])
    tx /= (np.max(np.abs(tx)) + 1e-9)
    sf.write(outfile, tx, FS)
    return tx

# ---------------- Demodulator ----------------
def estimate_snr(tone_hist: np.ndarray) -> float:
    if tone_hist.size == 0: return 0.0
    peak = np.max(tone_hist, axis=1)
    sorted_bins = np.sort(tone_hist, axis=1)
    noise = np.mean(sorted_bins[:, -2] + 1e-12)
    sig = np.mean(peak + 1e-12)
    return 10 * np.log10((sig**2) / (noise**2))

def demodulate(infile="aurora_tx.wav", expect=None):
    y, fs = sf.read(infile)
    if fs != FS: raise RuntimeError(f"Sample rate mismatch: {fs} != {FS}")
    y = bandpass(y, FREQ_BASE - 350, FREQ_BASE + 350)

    pre_t = np.arange(SYNC_LEN) / FS
    ref = (chirp(pre_t, f0=FREQ_BASE-100, f1=FREQ_BASE+300, t1=SYNC_LEN/FS, method="linear") +
           chirp(pre_t, f0=FREQ_BASE+300, f1=FREQ_BASE-100, t1=SYNC_LEN/FS, method="linear"))
    corr = np.correlate(y, ref, mode="valid")
    base = int(np.argmax(np.abs(corr)) + SYNC_LEN)

    # -------- Auto-alignment search (4-12 symbol offsets) --------
    best_offset, best_var = 0, 1e9
    freqs = [FREQ_BASE + k * TONE_STEP for k in range(N_TONES)]
    gtest = GoertzelBank(FS, SYM_SAMPLES, freqs)
    win = raised_cosine_window(SYM_SAMPLES)
    for offset_syms in range(4, 13):
        seg_start = base + offset_syms * SYM_SAMPLES
        sample = y[seg_start : seg_start + 20 * SYM_SAMPLES]
        if len(sample) < 20 * SYM_SAMPLES: break
        tone_idx = []
        for i in range(20):
            s = sample[i*SYM_SAMPLES:(i+1)*SYM_SAMPLES] * win
            mags = gtest.mags(s)
            tone_idx.append(np.argmax(mags))
        var = np.var(np.diff(tone_idx))
        if var < best_var:
            best_var, best_offset = var, offset_syms
    # skip additional preamble padding (≈ 8 symbols)
    # skip chirp + guard, then nudge forward by half a symbol to center window
    start = base + (best_offset + 8) * SYM_SAMPLES + SYM_SAMPLES // 2


    print(f"🔧 Auto-aligned start offset = {best_offset} symbols (var={best_var:.3g})")
    # --- scope the actual waveform where we're decoding ---
    print(f"🪞 start sample = {start}, total samples = {len(y)}")
    probe = y[start : start + 4096]
    sf.write("aurora_probe.wav", probe, FS)
    print("✅ wrote aurora_probe.wav (4 k samples around decode start)")

    # -------- Decode --------
    y = y[start:]
    n_syms = len(y) // SYM_SAMPLES
    if n_syms <= 0: return "", 0.0, np.zeros((0, N_TONES))
    gbank = GoertzelBank(FS, SYM_SAMPLES, freqs)
    tone_hist, syms = [], []
    for i in range(n_syms):
        seg = y[i*SYM_SAMPLES:(i+1)*SYM_SAMPLES]
        if len(seg) < SYM_SAMPLES: break
        mags = gbank.mags(seg * win)
        tone_hist.append(mags)
        syms.append(int(np.argmax(mags)))
    tone_hist = np.array(tone_hist)
    tone_idxs = np.array(syms, dtype=int)
    print("📊 First 40 detected tone indices:")
    print(tone_idxs[:40])

    bits_3 = syms_to_bits_3bit(tone_idxs)
    bits_dec = fec_decode(bits_3)


    whole = (len(bits_dec)//8)*8
    pkt = bits_to_bytes_big(bits_dec[:whole])
    if len(pkt) < 3:
        return "", estimate_snr(tone_hist), tone_hist
    length = int.from_bytes(pkt[0:2], "big")
    need = 2 + length + 1
    if len(pkt) < need:
        return "", estimate_snr(tone_hist), tone_hist
    body, rx_crc = pkt[:2+length], pkt[2+length]
    ok = (crc8(body) == rx_crc)
    payload = body[2:2+length]
    try: msg = payload.decode("ascii", errors="ignore")
    except: msg = ""
    snr = estimate_snr(tone_hist)
    if (expect and msg != expect) or not ok:
        print("⚠️ CRC {} — {}".format("OK" if ok else "FAIL",
                                       "message matches" if msg == expect else "message differs"))
    return msg, snr, tone_hist

# ---------------- Main ----------------
if __name__ == "__main__":
    print("🎙️ Aurora-GPT v6 — bin-aligned, Goertzel, CRC, auto-sync, single-run test")
    tx = modulate(MESSAGE)
    print(f"✅ Generated aurora_tx.wav ({len(tx)/FS:.2f}s)")
    msg, snr, tones = demodulate(expect=MESSAGE)
    print(f"📶 Estimated SNR ≈ {snr:.1f} dB\n")
    print("✅ Decoded text message:")
    print(msg if msg.strip() else "(no printable chars recovered)")
    if msg != MESSAGE:
        nshow = min(10, len(tones))
        print(f"⚠️ Debug (first {nshow} tone frames):")
        print(np.array(tones)[:nshow])
