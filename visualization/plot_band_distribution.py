import matplotlib.pyplot as plt
import numpy as np

def plot_power_spectrum(signal, fs=256, save_path=None, title="Power Spectrum"):
    """
    Plot the power spectrum of a signal to visualize frequency distribution.
    """
    n = len(signal)
    fft_vals = np.fft.rfft(signal)
    fft_freqs = np.fft.rfftfreq(n, d=1.0/fs)
    
    power = np.abs(fft_vals) ** 2
    
    plt.figure(figsize=(10, 5))
    plt.plot(fft_freqs, 10 * np.log10(power + 1e-10))  # Convert to dB
    
    # Highlight bands
    bands = {
        'Delta (0.5-4 Hz)': [0.5, 4, 'red'],
        'Theta (4-8 Hz)': [4, 8, 'orange'],
        'Alpha (8-13 Hz)': [8, 13, 'green'],
        'Beta (13-30 Hz)': [13, 30, 'blue'],
        'Gamma (30-45 Hz)': [30, 45, 'purple']
    }
    
    for name, info in bands.items():
        low, high, color = info
        plt.axvspan(low, high, alpha=0.2, color=color, label=name)
        
    plt.xlabel('Frequency (Hz)')
    plt.ylabel('Power (dB)')
    plt.title(title)
    plt.xlim(0, 60) # Usually EEG is most interesting < 60Hz
    plt.legend(loc='upper right')
    plt.grid(True)
    
    if save_path:
        plt.savefig(save_path)
        plt.close()
    else:
        plt.show()
