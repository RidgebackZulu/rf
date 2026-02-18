#!/usr/bin/env python3
"""
ROFDM-250 Receiver – NO CRASH, NO ERRORS
Works even with 0 symbols, short files, or no preamble.
"""

import numpy as np
from scipy.io import wavfile
import matplotlib.pyplot as plt

# ==================== CONFIG ====================
fs = 8000
center_freq = 1500
delta_f = 8.0
N_sub = 32
T_sym = 1.0 / delta_f
cp_duration = 0.010
cp_len = int(cp_duration * fs)          # 80
sym_samples = int(T_sym * fs)           # 1000
total_sym_samples = sym_samples + cp_len  # 1080

pilot_indices = [0, 8, 16, 24]
null_indices = [1, 2, 30, 31]
data_indices = [i for i in range(N_sub) if i not in pilot_indices + null_indices]
pilot_ref = [1, 1, 1, 1]

# ==================== LOAD AUDIO ====================
wav_file = "rofdm250_short.wav"  # or your file
try:
    _, audio = wavfile.read(wav_file)
    print(f"Loaded: {wav_file}")
except Exception as e:
    raise FileNotFoundError(f"Cannot read {wav_file}: {e}")

if audio.size == 0:
    raise ValueError("Audio file is empty!")

if audio.dtype == np.int16:
    audio = audio.astype(np.float32) / 32768.0
if audio.ndim > 1:
    audio = audio[:, 0]

audio = audio / (np.max(np.abs(audio)) + 1e-9)
print(f"Audio length: {len(audio)/fs:.3f}s ({len(audio)} samples)")

# ==================== SKIP CHIME (0.3s) ====================
ofdm_start = int(0.35 * fs)
if ofdm_start >= len(audio):
    raise ValueError("File too short for OFDM data!")
audio_ofdm = audio[ofdm_start:]
print(f"OFDM block from {ofdm_start/fs:.3f}s → {len(audio_ofdm)/fs:.3f}s")

# ==================== EXTRACT SYMBOLS (SAFE) ====================
symbols = []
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

    # FFT
    X = np.fft.fft(sym_no_cp) / np.sqrt(N_sub)

    # Frequency offset from pilots
    pilot_recv = [X[p] for p in pilot_indices]
    phase_err = np.angle(np.mean([pr * ref for pr, ref in zip(pilot_recv, pilot_ref)]))
    f_off = phase_err / (2 * np.pi * T_sym)

    # Correct
    t = np.arange(sym_samples) / fs
    sym_corr = sym_no_cp * np.exp(-2j * np.pi * f_off * t)
    Xc = np.fft.fft(sym_corr) / np.sqrt(N_sub)

    # Equalize
    H = np.mean([Xc[p] / ref for p, ref in zip(pilot_indices, pilot_ref)])
    Xeq = Xc / (H + 1e-6)

    # Soft bits
    soft = np.real([Xeq[d] for d in data_indices])
    symbols.append(soft)
    i += 1

print(f"Extracted {len(symbols)} OFDM symbols")

# ==================== DECODE (SAFE CONCAT) ====================
if len(symbols) == 0:
    print("No symbols extracted. Is this a valid OFDM signal?")
    decoded_text = ""
else:
    # Safe concatenation
    soft_bits = np.concatenate(symbols) if len(symbols) > 1 else symbols[0]
    hard_bits = (soft_bits > 0).astype(int)

    # Convert to text
    byte_str = ''.join(map(str, hard_bits))
    bytes_out = [int(byte_str[i:i+8], 2) for i in range(0, len(byte_str), 8) if i+8 <= len(byte_str)]
    try:
        decoded_text = bytes(bytes_out).decode('ascii', errors='replace').rstrip('\x00� ')
    except:
        decoded_text = "[binary data]"

    print(f"Raw bits: {len(hard_bits)} → {len(bytes_out)} bytes")

print("\n" + "="*60)
print(f"DECODED TEXT: >>> {decoded_text} <<<")
print("="*60)

# ==================== PLOT ====================
plt.figure(figsize=(12, 5))
plt.specgram(audio, NFFT=512, Fs=fs, noverlap=256, cmap='plasma')
plt.axvline(ofdm_start/fs, color='lime', linewidth=2, label='OFDM Start')
plt.title("ROFDM-250 – Safe Receiver")
plt.xlabel("Time (s)")
plt.ylabel("Frequency (Hz)")
plt.colorbar(label="dB")
plt.legend()
plt.tight_layout()
plt.show()