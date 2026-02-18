#!/usr/bin/env python3
"""
OFDM-N250 (FEC + Pilots + Sync) Receiver
Decodes the WAV produced by ofdm_n250_tx_fec_sync.py
"""

import numpy as np
import soundfile as sf
from scipy.signal import chirp, correlate

# -----------------------------
# Parameters (must match TX)
# -----------------------------
fs = 8000
center_freq = 1500
fft_size = 1024
used_bins = np.arange(-16, 16)
delta_f = fs / fft_size
tu = 1 / 7.8125
cp_ratio = 1/8
cp_len = int(fs * tu * cp_ratio)
ts = tu * (1 + cp_ratio)
symbol_len = int(fs * ts)
pilot_idx = np.arange(0, len(used_bins), 4)
data_idx = np.array([i for i in range(len(used_bins)) if i not in pilot_idx])

# -----------------------------
# Viterbi decoder (hard decision)
# -----------------------------
def viterbi_decode(bits):
    G1, G2 = 0o133, 0o171
    K = 7; n_states = 1 << (K-1)
    mask1 = np.array([(G1>>i)&1 for i in range(K)], np.uint8)
    mask2 = np.array([(G2>>i)&1 for i in range(K)], np.uint8)
    pm = np.full(n_states, 1e9); pm[0] = 0
    path = np.zeros((len(bits)//2, n_states), np.uint8)
    for t in range(0, len(bits), 2):
        new = np.full(n_states, 1e9)
        for s in range(n_states):
            for b in (0,1):
                prev = ((s>>1)|(b<<(K-2))) & (n_states-1)
                reg = np.array([(prev>>i)&1 for i in range(K)], np.uint8)
                o1 = np.sum(reg&mask1)%2; o2=np.sum(reg&mask2)%2
                dist=(bits[t]!=o1)+(bits[t+1]!=o2)
                m=pm[prev]+dist
                if m<new[s]: new[s]=m; path[t//2,s]=b
        pm=new
    s=np.argmin(pm); dec=[]
    for t in range(len(bits)//2-1,-1,-1):
        b=path[t,s]; dec.append(b)
        s=((s>>1)|(b<<(K-2)))&(n_states-1)
    dec.reverse(); return np.array(dec,np.uint8)

# -----------------------------
# OFDM utilities
# -----------------------------
def demod_ofdm_symbol(frame):
    s=frame[cp_len:cp_len+fft_size]
    spec=np.fft.fftshift(np.fft.fft(s))
    start=fft_size//2-len(used_bins)//2
    return spec[start:start+len(used_bins)]

# -----------------------------
# Load WAV and synchronize on chirp
# -----------------------------
sig, fsr = sf.read("OFDMN250_FEC_SYNC_AC0AZ.wav"); assert fsr==fs
t=np.linspace(0,0.25,int(fs*0.25),endpoint=False)
ref=chirp(t,0,0.25,250)
corr=np.abs(correlate(sig,ref))
start=np.argmax(corr)
sig=sig[start:]
print(f"Coarse start @ {start/fs:.2f}s")

# Baseband mix
time=np.arange(len(sig))/fs
bb=sig*np.exp(-1j*2*np.pi*center_freq*time)

# Slice into OFDM frames
n_sym=len(bb)//symbol_len
frames=[bb[i*symbol_len:(i+1)*symbol_len] for i in range(n_sym)]
frames=[f for f in frames if len(f)==symbol_len]

# Demodulate symbols (skip preamble)
specs=[demod_ofdm_symbol(f) for f in frames[6:]]  # skip 6 preamble frames

# Pilot phase correction
phases=np.angle(np.mean(np.array(specs)[:,pilot_idx],axis=1))
corr=[]
for k,s in enumerate(specs):
    s*=np.exp(-1j*phases[k]); corr.append(s)
corr=np.array(corr)

# BPSK demap
bits=(np.real(corr[:,data_idx])>0).astype(np.uint8).flatten()

# Decode FEC → ASCII
decoded=viterbi_decode(bits)
nbytes=len(decoded)//8
msg_bytes=np.packbits(decoded[:nbytes*8])
msg=msg_bytes.tobytes().decode("ascii","ignore")

print("\n✅ Recovered message:")
print(msg)
