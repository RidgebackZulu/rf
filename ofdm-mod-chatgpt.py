#!/usr/bin/env python3
"""
OFDM-N250 (FEC + Pilots + Sync) Transmitter
Creates a ~6 s WAV carrying:  "CQ CQ CQ DE AC0AZ AC0AZ AC0AZ"
"""

import numpy as np
import soundfile as sf
from scipy.signal import chirp, windows
import matplotlib.pyplot as plt

# -----------------------------
# Parameters
# -----------------------------
fs = 8000
center_freq = 1500
fft_size = 1024
used_bins = np.arange(-16, 16)  # 32 carriers
delta_f = fs / fft_size
tu = 1 / 7.8125                 # 0.128 s
cp_ratio = 1/8
cp_len = int(fs * tu * cp_ratio)
ts = tu * (1 + cp_ratio)
symbol_rate = 1 / ts
pilot_idx = np.arange(0, len(used_bins), 4)
data_idx = np.array([i for i in range(len(used_bins)) if i not in pilot_idx])

print(f"Symbol rate {symbol_rate:.2f} sym/s, data tones={len(data_idx)} pilots={len(pilot_idx)}")

# -----------------------------
# Convolutional encoder
# -----------------------------
def conv_encode(bits):
    G1, G2 = 0o133, 0o171
    shift = np.zeros(7, dtype=np.uint8)
    out = []
    mask1 = np.array([(G1 >> i) & 1 for i in range(7)], dtype=np.uint8)
    mask2 = np.array([(G2 >> i) & 1 for i in range(7)], dtype=np.uint8)
    for b in bits:
        shift = np.roll(shift, 1)
        shift[0] = b
        o1 = np.sum(shift & mask1) % 2
        o2 = np.sum(shift & mask2) % 2
        out.extend([o1, o2])
    return np.array(out, np.uint8)

# -----------------------------
# OFDM builder
# -----------------------------
def ofdm_symbol(bits, pilot_phase):
    """Build one OFDM symbol with BPSK data and pilot tones."""
    bpsk = 2*bits - 1
    spectrum = np.zeros(fft_size, dtype=complex)
    start = fft_size//2 - len(used_bins)//2
    carriers = np.zeros(len(used_bins), dtype=complex)
    carriers[data_idx] = bpsk
    carriers[pilot_idx] = np.exp(1j*pilot_phase[pilot_idx])
    spectrum[start:start+len(used_bins)] = carriers
    time = np.fft.ifft(np.fft.ifftshift(spectrum))
    out = np.concatenate([time[-cp_len:], time])
    out *= windows.tukey(len(out), 0.1)
    return np.real(out)

# -----------------------------
# Preamble
# -----------------------------
def updown_chirp(up=True, dur=0.25, f0=0, f1=250, amp=0.5):
    t = np.linspace(0, dur, int(fs*dur), endpoint=False)
    if not up: f0, f1 = f1, f0
    return amp * chirp(t, f0, dur, f1, method="linear")

def tri_tone(dur=0.15, repeat=3, amp=0.4):
    freqs = np.array([-12, 0, 12])*delta_f + center_freq
    t = np.linspace(0, dur, int(fs*dur), endpoint=False)
    tone = np.sum([np.sin(2*np.pi*f*t) for f in freqs], axis=0)
    return np.tile(amp*tone, repeat)

# -----------------------------
# Message bits
# -----------------------------
msg = "CQ CQ CQ DE AC0AZ AC0AZ AC0AZ"
bits = np.unpackbits(np.frombuffer(msg.encode("ascii"), dtype=np.uint8))
coded = conv_encode(bits)
bits_per_symbol = len(data_idx)
needed_symbols = int(np.ceil(len(coded) / bits_per_symbol))
total_bits = needed_symbols * bits_per_symbol
pad = total_bits - len(coded)
coded = np.concatenate([coded, np.zeros(pad, np.uint8)])
coded = coded.reshape((needed_symbols, bits_per_symbol))
print(f"TX symbols = {needed_symbols}, duration ≈ {needed_symbols/symbol_rate:.2f}s")

print(f"Encoded bits {len(coded)*len(data_idx)}, symbols {len(coded)}, duration ≈ {len(coded)/symbol_rate:.1f}s")

# -----------------------------
# Assemble waveform
# -----------------------------
pilot_phase = np.random.rand(len(used_bins))*2*np.pi
wave = [updown_chirp(True), updown_chirp(False), tri_tone()]
for blk in coded:
    sym = ofdm_symbol(blk, pilot_phase)
    pilot_phase += 0.2
    t = np.arange(len(sym))/fs
    wave.append(np.sin(2*np.pi*center_freq*t)*sym)

wave = np.concatenate(wave)
wave /= np.max(np.abs(wave)) * 1.05

sf.write("OFDMN250_FEC_SYNC_AC0AZ.wav", wave, fs)
print("✅ Saved WAV: OFDMN250_FEC_SYNC_AC0AZ.wav (%.2f s)" % (len(wave)/fs))

# optional waterfall preview
plt.specgram(wave, NFFT=512, Fs=fs, noverlap=460, cmap="turbo")
plt.ylim(center_freq-200, center_freq+200)
plt.title("OFDM-N250 TX Waterfall")
plt.xlabel("Time (s)"); plt.ylabel("Hz")
plt.tight_layout(); plt.savefig("OFDMN250_FEC_SYNC_waterfall.png", dpi=150)
