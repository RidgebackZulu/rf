
"""
ROFDM-250: Resilient 250 Hz OFDM Mode
Sends: CQ CQ CQ DE AC0AZ AC0AZ AC0AZ
Features: Chime + Staircase + FEC + Interleaving
"""

import numpy as np
from scipy.io import wavfile
from scipy.signal import lfilter

# ==================== CONFIGURATION ====================
fs = 8000
center_freq = 1500
delta_f = 8.0
N_sub = 32
T_sym = 1.0 / delta_f
cp_duration = 0.010
cp_len = int(cp_duration * fs)
sym_samples = int(T_sym * fs)
total_sym_samples = sym_samples + cp_len

pilot_indices = [0, 8, 16, 24]
null_indices = [1, 2, 30, 31]
data_indices = [i for i in range(N_sub) if i not in pilot_indices + null_indices]
bits_per_symbol = len(data_indices)  # 24

sub_freqs = center_freq + (np.arange(N_sub) - N_sub//2) * delta_f

# ==================== TEXT MESSAGE ====================
message = "CQ CQ CQ DE AC0AZ AC0AZ AC0AZ"
print(f"Message: '{message}'")

# Convert to bits
def text_to_bits(text):
    return np.unpackbits(np.frombuffer(text.encode('ascii'), dtype=np.uint8), bitorder='big')

raw_bits = text_to_bits(message.upper())
print(f"Raw bits: {len(raw_bits)}")

# ==================== CONVOLUTIONAL ENCODING (r=1/2, K=7) ====================
G1 = 0b1111001  # 171 octal
G2 = 0b1011011  # 133 octal

def conv_encode(bits):
    encoded = []
    reg = 0
    for b in bits:
        reg = ((reg << 1) | b) & 0b1111111
        out1 = bin(reg & G1).count('1') % 2
        out2 = bin(reg & G2).count('1') % 2
        encoded.extend([out1, out2])
    return np.array(encoded, dtype=np.int8)

coded_bits = conv_encode(raw_bits)
print(f"After FEC (r=1/2): {len(coded_bits)} bits")

# ==================== BLOCK INTERLEAVER (20x20) ====================
def interleave(bits, rows=20, cols=20):
    n = rows * cols
    if len(bits) > n:
        bits = bits[:n]
    pad = n - len(bits)
    if pad:
        bits = np.pad(bits, (0, pad), constant_values=0)
    return bits.reshape(rows, cols).T.flatten()

interleaved = interleave(coded_bits)
print(f"After interleaving: {len(interleaved)} bits")

# ==================== RAISED-COSINE FILTER ====================
def rcos_filter(beta=0.25, sps=4, span=8):
    Ts = 1.0 / sps
    t = np.arange(-span*sps, span*sps + 1) * Ts
    h = np.sinc(t / Ts) * np.cos(np.pi * beta * t / Ts)
    denom = 1 - (2 * beta * t / Ts)**2
    denom[np.abs(denom) < 1e-8] = 1e-8
    h /= denom
    h[np.abs(t) < 1e-12] = 1.0
    h[np.abs(np.abs(4*beta*t/Ts) - 1) < 1e-8] = (np.pi/4) * np.sinc(1/(2*beta))
    h /= np.sqrt(np.sum(h**2))
    return h

rc_taps = rcos_filter()
upsample = 4

# ==================== CHIME (PLEASANT PREAMBLE) ====================
def generate_chime(duration=0.3):
    t = np.linspace(0, duration, int(duration * fs), endpoint=False)
    f1, f2, f3 = 900, 1100, 1350
    chime = (np.sin(2*np.pi*f1*t) +
             0.7*np.sin(2*np.pi*f2*t) +
             0.5*np.sin(2*np.pi*f3*t))
    return chime * np.hanning(len(t))

# ==================== STAIRCASE VISUAL PREAMBLE ====================
def staircase_preamble(ascending=True):
    symbol = np.zeros(total_sym_samples)
    step = total_sym_samples // len(data_indices)
    pilot_vals = [1, -1, 1, -1]
    indices = data_indices if ascending else data_indices[::-1]
    for i, idx in enumerate(indices):
        bits = np.zeros(bits_per_symbol)
        bits[data_indices.index(idx)] = 1
        mini = ofdm_symbol(bits, pilot_vals)
        s = i * step
        e = min(s + step, total_sym_samples)
        symbol[s:e] += mini[:e-s]
    return symbol

# ==================== OFDM SYMBOL GENERATOR ====================
def ofdm_symbol(data_chunk, pilots):
    X = np.zeros(N_sub, dtype=complex)
    for i, p in zip(pilot_indices, pilots):
        X[i] = p
    bpsk = 2.0 * data_chunk - 1.0
    for i, b in zip(data_indices, bpsk):
        X[i] = b
    x = np.fft.ifft(X) * np.sqrt(N_sub)
    x_cp = np.concatenate([x[-cp_len:], x]).real

    x_up = np.zeros(len(x_cp) * upsample)
    x_up[::upsample] = x_cp
    x_shaped = lfilter(rc_taps, 1.0, x_up)
    return x_shaped[len(rc_taps)-1::upsample][:total_sym_samples]

# ==================== BUILD FULL SIGNAL ====================
signal = []

# 1. Chime
signal.append(generate_chime())

# 2. Ascending staircase (visual ID)
signal.append(staircase_preamble(ascending=True))

# 3. Sync symbol
sync_pilots = [1, 1, 1, 1]
sync_data = np.tile([1,0,1,1,0,0,1,0], 3)[:bits_per_symbol]
signal.append(ofdm_symbol(sync_data, sync_pilots))

# 4. Data symbols
pilot_seq = [1, -1, 1, -1]
idx = 0
while idx < len(interleaved):
    chunk = interleaved[idx:idx + bits_per_symbol]
    if len(chunk) < bits_per_symbol:
        chunk = np.pad(chunk, (0, bits_per_symbol - len(chunk)), constant_values=0)
    signal.append(ofdm_symbol(chunk, pilot_seq))
    idx += bits_per_symbol

# 5. Descending staircase (end marker)
signal.append(staircase_preamble(ascending=False))

# Concatenate
tx_signal = np.concatenate(signal)
tx_signal = tx_signal / np.max(np.abs(tx_signal)) * 0.8

# Save
output_file = "rofdm250_cq_ac0az.wav"
wavfile.write(output_file, fs, np.int16(tx_signal * 32767))

# Stats
duration = len(tx_signal) / fs
symbols = (len(interleaved) + bits_per_symbol - 1) // bits_per_symbol + 3
wpm = (len(message) / 5) / (duration / 60)

print(f"\nSUCCESS: '{output_file}' generated")
print(f"Duration: {duration:.1f}s | Symbols: {symbols} | Speed: ~{wpm:.1f} WPM")
print("Transmit via SSB (USB), center at 1500 Hz")
print("Waterfall: Chime → Staircase ↑ → OFDM block → Staircase ↓")