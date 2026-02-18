#!/usr/bin/env python3
import numpy as np
from scipy.io.wavfile import read
import math

# --- Varicode map (reverse lookup) ---
VARICODE = {
    '101110': 'A', '111010101': 'B', '1110101': 'C', '111010': 'D',
    '1': 'E', '101011101': 'F', '1110111': 'G', '1010101': 'H',
    '101': 'I', '1011101110111': 'J', '111010111': 'K', '1011101': 'L',
    '111011': 'M', '11101': 'N', '1110111': 'O', '101110111': 'P',
    '111011101': 'Q', '1010111': 'R', '10101': 'S', '111': 'T',
    '101011': 'U', '101010111': 'V', '10111011': 'W', '1110101011': 'X',
    '1110101110111': 'Y', '11101110101': 'Z', '00': ' '
}
REV_VARICODE = {v: k for k, v in VARICODE.items()}

def decode_varicode(bits):
    """Decode a Varicode bit string into text."""
    chars = []
    current = ''
    zero_count = 0
    for b in bits:
        if b == '1':
            current += '1'
            zero_count = 0
        else:
            zero_count += 1
            if zero_count == 1:
                current += '0'
            elif zero_count == 2:
                # two zeros = char separator
                if current in VARICODE:
                    chars.append(VARICODE[current])
                current = ''
                zero_count = 0
    if current in VARICODE:
        chars.append(VARICODE[current])
    return ''.join(chars)

class PSK31Demod:
    def __init__(self, filename="psk31_tx.wav", samp_rate=8000, baud=31.25, freq=1000):
        self.filename = filename
        self.samp_rate = samp_rate
        self.baud = baud
        self.freq = freq

    def run(self):
        rate, data = read(self.filename)
        if rate != self.samp_rate:
            raise ValueError(f"Expected {self.samp_rate} Hz, got {rate} Hz")
        if data.ndim > 1:
            data = data[:, 0]
        signal = data.astype(np.float32) / 32768.0

        # Mix down
        t = np.arange(len(signal)) / self.samp_rate
        carrier = np.cos(2 * np.pi * self.freq * t)
        mixed = signal * carrier

        # Low-pass filter (moving average)
        win = int(self.samp_rate / (2 * self.baud))
        filt = np.convolve(mixed, np.ones(win)/win, mode='same')

        # Symbol timing
        sps = int(self.samp_rate / self.baud)
        symbols = [np.sign(np.mean(filt[i:i+sps])) for i in range(0, len(filt), sps)]
        bits = ''.join(['1' if s > 0 else '0' for s in symbols])

        text = decode_varicode(bits)
        print("✅ Decoded text message:")
        print(text)
        return text

if __name__ == "__main__":
    PSK31Demod().run()
