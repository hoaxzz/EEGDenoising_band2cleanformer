import numpy as np

def decompose_bands(signal, fs=256, bands=None):
    """
    Decompose an EEG signal into frequency bands using FFT, frequency masking, and inverse FFT.
    
    Args:
        signal (np.ndarray): 1D signal array (shape: [time/samples]).
        fs (int): Sampling frequency.
        bands (dict): Dictionary mapping band names to [low_freq, high_freq] lists.
        
    Returns:
        dict: A dictionary where keys are band names and values are the reconstructed
              time-domain signals (np.ndarray) for those bands.
    """
    if bands is None:
        bands = {
            'delta': [0.5, 4],
            'theta': [4, 8],
            'alpha': [8, 13],
            'beta': [13, 30],
            'gamma': [30, 45],
            'high_freq': [45, fs/2]
        }
    
    n = len(signal)
    
    # 1. Compute FFT
    signal_fft = np.fft.rfft(signal)
    freqs = np.fft.rfftfreq(n, d=1.0/fs)
    
    band_signals = {}
    
    # 2. Iterate through each band, apply mask, and compute iFFT
    for band_name, (low, high) in bands.items():
        # Create a frequency mask for the current band
        mask = (freqs >= low) & (freqs < high)
        
        # Apply mask to FFT coefficients
        masked_fft = signal_fft.copy()
        masked_fft[~mask] = 0
        
        # Compute inverse FFT to get the band-specific signal back in time domain
        band_signal = np.fft.irfft(masked_fft, n=n)
        band_signals[band_name] = band_signal
        
    return band_signals
