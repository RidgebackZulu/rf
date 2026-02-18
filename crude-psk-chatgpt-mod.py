#!/usr/bin/env python3
import numpy as np
from scipy.io.wavfile import write

# --- Varicode map ---
VARICODE = {
    'A': '101110', 'B': '111010101', 'C': '1110101', 'D': '111010',
    'E': '1', 'F': '101011101', 'G': '1110111', 'H': '1010101',
    'I': '101', 'J': '1011101110111', 'K': '111010111', 'L': '1011101',
    'M': '111011', 'N': '11101', 'O': '1110111', 'P': '101110111',
    'Q': '111011101', 'R': '1010111', 'S': '10101', 'T': '111',
    'U': '101011', 'V': '101010111', 'W': '10111011', 'X': '1110101011',
    'Y': '1110101110111', 'Z': '11101110101', ' ': '00'
}

def text_to_bits(text):
    bits = ""
    for c in text.upper():
        bits += VARICODE.get(c, "00") + "00"
    return bits

class PSK31Modulator:
    def __init__(self, text, samp_rate=8000, baud=31.25, freq=1000):
        self.text = text
        self.samp_rate = samp_rate
        self.baud = baud
        self.freq = freq

    def run(self):
        bits = text_to_bits(self.text)
        samples_per_symbol = int(self.samp_rate / self.baud)

        # Differential encoding
        phase = 0
        phases = []
        for b in bits:
            if b == '1':
                phase += np.pi  # flip 180°
            phases.append(phase)

        # Expand symbols and create waveform
        phases_expanded = np.repeat(phases, samples_per_symbol)
        t = np.arange(len(phases_expanded)) / self.samp_rate
        waveform = np.cos(2 * np.pi * self.freq * t + phases_expanded)

        waveform = waveform / np.max(np.abs(waveform))
        write("psk31_tx.wav", self.samp_rate, (waveform * 32767).astype(np.int16))
        print("✅ Wrote psk31_tx.wav (DPSK)")
        print(f"Message: {self.text}")

if __name__ == "__main__":
    msg = input("Enter message: ")
    PSK31Modulator(msg).run()
