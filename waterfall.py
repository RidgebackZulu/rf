import matplotlib.pyplot as plt
import soundfile as sf
import numpy as np

# --- Parameters from your script ---
FS = 8000
SYM_SAMPLES = 128  # This is the NFFT value for 1-symbol resolution
FREQ_BASE = 1500.0
TONE_STEP = 62.5
N_TONES = 8
# ---

# Load the audio file
infile = "aurora_tx.wav"
try:
    y, fs = sf.read(infile)
    if fs != FS:
        print(f"Warning: Sample rate mismatch. Expected {FS}, got {fs}")
except Exception as e:
    print(f"Error loading audio file: {e}")
    exit()

# Calculate frequency limits for the plot
freq_low = FREQ_BASE - 200
freq_high = FREQ_BASE + (N_TONES * TONE_STEP) + 200
    
print(f"Plotting waterfall from {freq_low} Hz to {freq_high} Hz...")

# --- Create the Waterfall Plot ---
plt.figure(figsize=(10, 8))

# 1. Calculate the spectrogram data using plt.specgram
#    This returns the spectrum (Pxx), frequencies (freqs), and time bins (bins)
Pxx, freqs, bins, im = plt.specgram(
    y,
    NFFT=SYM_SAMPLES,
    Fs=FS,
    noverlap=SYM_SAMPLES - 16, # High overlap for a smooth waterfall
    cmap='viridis',
    scale='dB' # Use dB scale
)

# 2. Clear the figure. We only wanted the data, not the default plot.
plt.clf()

# 3. Convert power to dB. We do this manually as specgram's 'dB' scale
#    can be problematic when replotting. 10 * log10(Pxx).
#    Add a small epsilon to avoid log(0).
Pxx_dB = 10 * np.log10(Pxx + 1e-12)

# 4. Use imshow to plot the data in the orientation we want
#    We plot Pxx_dB so that frequency is on the x-axis and time is on the y-axis
plt.imshow(
    Pxx_dB,
    aspect='auto',        # Fit the plot to the window
    origin='upper',       # Put time=0 at the top
    cmap='viridis',       # Use the same colormap
    extent=[freqs[0], freqs[-1], bins[-1], bins[0]] # Set axis labels
)

plt.title('GQRX-Style Waterfall')
plt.xlabel('Frequency (Hz)')
plt.ylabel('Time (s)')

# 5. Zoom in on our frequencies of interest (now on the x-axis)
plt.xlim(freq_low, freq_high)

plt.colorbar(label='Intensity (dB)')
plt.show()