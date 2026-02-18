#!/usr/bin/env python3
"""
ROFDM-250 Receiver – works with short test files (0.68 s)
Decodes the CQ message even when only a few symbols are present.
"""

import numpy as np
from scipy.io import wavfile
from scipy.signal import correlate, find_peaks
import matplotlib.pyplot as plt

# --------------------- CONFIG (MUST MATCH TX) ---------------------
fs = 8000
center_freq = 1500
delta_f = 8.0
N_sub = 32
T_sym = 1.0 / delta_f
cp_duration = 0.010
cp_len = int(cp_duration * fs)          # 80 samples
sym_samples = int(T_sym * fs)           # 1000 samples
total_sym_samples = sym_samples + cp_len   # 1080 samples

pilot_indices = [0, 8, 16, 24]
null_indices = [1, 2, 30, 31]
data_indices = [i for i in range(N_sub)
                if i not in pilot_indices + null_indices]
bits_per_symbol = len(data_indices)     # 24

sync_pilots_known = [1, 1, 1, 1]        # same as TX sync symbol
sync_data_known = np.tile([1,0,1,1,0,0,1,0], 3)[:bits_per_symbol]

G1 = 0b1111001
G2 = 0b1011011

# --------------------- LOAD AUDIO ---------------------
wav_file = "rofdm250_cq_ac0az.wav"      # <-- your 0.68 s file
fs_wav, audio = wavfile.read(wav_file)
if audio.dtype == np.int16:
    audio = audio.astype(np.float32) / 32768.0
if audio.ndim > 1:
    audio = audio[:, 0]

print(f"Loaded: {len(audio)/fs_wav:.2f}s audio ({len(audio)} samples)")

# Resample if needed
if fs_wav != fs:
    from scipy.signal import resample_poly
    audio = resample_poly(audio, fs, fs_wav)
    print(f"Resampled to {fs} Hz → {len(audio)} samples")

audio = audio / (np.max(np.abs(audio)) + 1e-9)

# --------------------- STAIRCASE REFERENCE (single symbol) ---------------------
staircase_freq = np.zeros(N_sub, dtype=complex)
for idx in data_indices:
    staircase_freq[idx] = 1.0
staircase_time = np.fft.ifft(staircase_freq) * np.sqrt(N_sub)
staircase_ref = np.concatenate([staircase_time.real, np.zeros(cp_len)])  # + CP
print(f"Staircase reference length: {len(staircase_ref)} samples")

# --------------------- PREAMBLE DETECTION ---------------------
# Limit search to first 2 s (covers chime + staircase)
search_len = int(2.0 * fs)
corr = np.abs(correlate(audio[:search_len], staircase_ref, mode='valid'))
corr = corr / (np.max(corr) + 1e-9)

peak_idx = np.argmax(corr)
peak_val = corr[peak_idx]

if peak_val < 0.35:
    plt.plot(corr); plt.title("Correlation (too low)"); plt.show()
    raise ValueError("Preamble not strong enough – wrong file?")

print(f"Preamble peak at sample {peak_idx} (value={peak_val:.3f})")

# --------------------- START OF OFDM DATA ---------------------
# Layout: chime → staircase → sync → data
ofdm_start = peak_idx + len(staircase_ref)          # skip staircase + CP
if ofdm_start >= len(audio):
    raise ValueError("File ends before OFDM data begins!")
audio_ofdm = audio[ofdm_start:]
print(f"OFDM block starts at {ofdm_start/fs:.3f}s, length {len(audio_ofdm)/fs:.3f}s")

# --------------------- CP TIMING SYNC (small window) ---------------------
def cp_timing_sync(sig, cp_len, sym_len):
    """Return offset in [-sym_len//4, +sym_len//4]"""
    best, best_off = -1, 0
    for off in range(-sym_len//4, sym_len//4 + 1, 2):
        seg = sig[abs(off):abs(off)+sym_len*3]
        if len(seg) < sym_len + cp_len: continue
        cp = seg[:cp_len]
        sym = seg[cp_len:cp_len+sym_len]
        c = np.abs(np.vdot(cp, sym[-cp_len:]))
        if c > best:
            best, best_off = c, off
    return best_off

cp_offset = cp_timing_sync(audio_ofdm, cp_len, sym_samples)
print(f"CP timing offset: {cp_offset} samples")

if cp_offset > 0:
    audio_ofdm = audio_ofdm[cp_offset:]
elif cp_offset < 0:
    audio_ofdm = np.pad(audio_ofdm, (-cp_offset, 0))

# --------------------- EXTRACT SYMBOLS ---------------------
symbols = []
freq_offsets = []

i = 0
while True:
    start = i * total_sym_samples
    if start + total_sym_samples > len(audio_ofdm):
        break
    sym = audio_ofdm[start:start + total_sym_samples]
    if len(sym) < total_sym_samples:
        break

    sym_no_cp = sym[cp_len:]
    if len(sym_no_cp) != sym_samples:
        break

    X = np.fft.fft(sym_no_cp) / np.sqrt(N_sub)

    # ---- frequency offset from pilots ----
    pilot_recv = [X[p] for p in pilot_indices]
    phase_err = np.angle(np.mean([pr * np.conj(ref)
                                 for pr, ref in zip(pilot_recv, sync_pilots_known)]))
    f_off = phase_err / (2 * np.pi * T_sym)
    freq_offsets.append(f_off)

    # ---- correct offset ----
    t = np.arange(sym_samples) / fs
    sym_corr = sym_no_cp * np.exp(-2j * np.pi * f_off * t)
    X_corr = np.fft.fft(sym_corr) / np.sqrt(N_sub)

    # ---- equalise ----
    H_est = np.mean([X_corr[p] / sync_pilots_known[j]
                     for j, p in enumerate(pilot_indices)])
    X_eq = X_corr / (H_est + 1e-6)

    soft = np.real([X_eq[d] for d in data_indices])
    symbols.append(soft)
    i += 1

print(f"Extracted {len(symbols)} OFDM symbols")

# --------------------- VITERBI ---------------------
soft_bits = np.concatenate(symbols[1:])   # drop sync symbol
soft_bits = np.clip(soft_bits, -3, 3)
llr = 2.5 * soft_bits

states = 64
trellis = np.zeros((states, 2), dtype=int)
output  = np.zeros((states, 2, 2), dtype=int)
for s in range(states):
    for inp in [0,1]:
        ns = ((s << 1) | inp) & 0b111111
        o1 = bin(ns & G1).count('1') % 2
        o2 = bin(ns & G2).count('1') % 2
        trellis[s, inp] = ns
        output[s, inp] = [o1, o2]

def viterbi_decode(llr_bits):
    if len(llr_bits) < 2: return np.array([], dtype=int)
    T = len(llr_bits) // 2
    metric = np.full(states, 1e10); metric[0] = 0
    prev   = np.zeros((T, states), dtype=int)
    for t in range(T):
        for s in range(states):
            if metric[s] > 1e9: continue
            for inp in [0,1]:
                ns = trellis[s, inp]
                br = llr_bits[2*t] * (1 - 2*output[s,inp,0]) + \
                     llr_bits[2*t+1] * (1 - 2*output[s,inp,1])
                new_m = metric[s] - br
                if new_m < metric[ns]:
                    metric[ns] = new_m
                    prev[t, ns] = s
    s = np.argmin(metric)
    path = []
    for t in range(T-1, -1, -1):
        path.append(s)
        s = prev[t, s]
    decoded = []
    for i in range(T-1):
        decoded.append(((path[i] >> 1) ^ path[i+1]) & 1)
    return np.array(decoded[::-1], dtype=int)

coded = viterbi_decode(llr)

# --------------------- DE-INTERLEAVE ---------------------
def deinterleave(bits, rows=20, cols=20):
    n = rows * cols
    bits = bits[:n]
    if len(bits) < n:
        bits = np.pad(bits, (0, n-len(bits)))
    return bits.reshape(cols, rows).T.flatten()

deint = deinterleave(coded)

# --------------------- FINAL TEXT ---------------------
raw = deint[:len(deint)//2]
txt = np.packbits(raw).tobytes().decode('ascii', errors='replace').rstrip('\x00� ')
print("\n" + "="*60)
print(f"DECODED TEXT: >>> {txt} <<<")
print("="*60)

# --------------------- PLOT ---------------------
plt.figure(figsize=(12,5))
plt.specgram(audio, NFFT=512, Fs=fs, noverlap=256, cmap='plasma')
plt.axvline(ofdm_start/fs, color='lime', lw=2, label='OFDM start')
plt.title("ROFDM-250 – Short file decode")
plt.xlabel("Time (s)"); plt.ylabel("Frequency (Hz)")
plt.colorbar(label="dB"); plt.legend(); plt.tight_layout(); plt.show()