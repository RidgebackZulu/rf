import numpy as np
import soundfile as sf
from scipy.signal import butter, lfilter, hilbert
import matplotlib.pyplot as plt

FS = 8000        # sample rate
BAUD = 31.25     # symbol rate
SHIFT = 170      # Hz separation
F_MARK = 1000    # tone 1
F_SPACE = F_MARK + SHIFT
SYMBOL_LEN = int(FS / BAUD)

# ---------------- Modulator ---------------- #
def text_to_bits(text):
    return ''.join(format(ord(c), '07b') for c in text)

def bfsq_modulate(msg, filename='tx.wav'):
    bits = text_to_bits(msg)
    t = np.arange(len(bits) * SYMBOL_LEN) / FS
    freq = np.repeat([F_MARK if b == '1' else F_SPACE for b in bits], SYMBOL_LEN)
    phase = 2 * np.pi * np.cumsum(freq) / FS
    signal = np.sin(phase)
    sf.write(filename, signal, FS)
    print(f"✅ Wrote {filename} ({len(bits)/BAUD:.1f}s)")
    show_waterfall(signal, FS, title="BFSK Modulated Signal (TX)")
    return signal

# ---------------- Filters ---------------- #
def butter_bandpass(low, high, fs, order=4):
    b, a = butter(order, [low/(fs/2), high/(fs/2)], btype='band')
    return b, a

def bandpower(x):
    return np.sum(x**2)

# ---------------- Demodulator ---------------- #
def bfsq_demodulate(filename='tx.wav'):
    sig, fs = sf.read(filename)
    b1, a1 = butter_bandpass(F_MARK-50, F_MARK+50, fs)
    b2, a2 = butter_bandpass(F_SPACE-50, F_SPACE+50, fs)

    mark = lfilter(b1, a1, sig)
    space = lfilter(b2, a2, sig)
    mark_env = np.abs(hilbert(mark))
    space_env = np.abs(hilbert(space))

    bits = []
    for i in range(0, len(sig), SYMBOL_LEN):
        m_pwr = bandpower(mark_env[i:i+SYMBOL_LEN])
        s_pwr = bandpower(space_env[i:i+SYMBOL_LEN])
        bits.append('1' if m_pwr > s_pwr else '0')

    chars = []
    for i in range(0, len(bits)-6, 7):
        bstr = ''.join(bits[i:i+7])
        try:
            chars.append(chr(int(bstr, 2)))
        except:
            pass
    text = ''.join(chars)

    print("✅ Decoded text:", text)
    show_waterfall(sig, fs, title="Received BFSK Signal (RX)")
    return text

# ---------------- True Rotated Waterfall ---------------- #
def show_waterfall(signal, fs, title="Waterfall"):
    from matplotlib.mlab import specgram  # use mlab for direct data access
    Pxx, freqs, bins = specgram(signal, NFFT=512, Fs=fs, noverlap=256)

    # Convert to dB
    Pxx_dB = 10 * np.log10(Pxx + 1e-12)

    # Rotate 90° so time is on Y-axis
    # After rotation:
    #   - X-axis: frequency (Hz)
    #   - Y-axis: time (s), newest at top
    img = np.rot90(Pxx_dB)
    img = np.flipud(img)  # so newest is at top

    plt.figure(figsize=(6, 5))
    extent = [freqs[0], freqs[-1], 0, bins[-1]]  # time now vertical
    plt.imshow(img, aspect='auto', extent=extent, cmap='magma')
    plt.title(title)
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Time (s) — newest at top")
    plt.colorbar(label='Intensity (dB)')
    plt.tight_layout()
    plt.show()

# ---------------- Example ---------------- #
if __name__ == "__main__":
    msg = input("Enter message: ")
    bfsq_modulate(msg)
    bfsq_demodulate('tx.wav')
