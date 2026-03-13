import numpy as np
from scipy.stats import pearsonr


def calculate_rrmse(clean, denoised):
    """
    Calculate Relative Root Mean Square Error in the TIME domain (RRMSEt).
    Formula: RRMSEt = RMS(clean - denoised) / RMS(clean)
    Works on batches: input shape [Batch, Time] or 1D arrays.
    """
    rms_diff  = np.sqrt(np.mean((clean - denoised) ** 2, axis=-1))
    rms_clean = np.sqrt(np.mean(clean ** 2, axis=-1))

    # Avoid division by zero
    rms_clean = np.where(rms_clean == 0, 1e-10, rms_clean)

    return float(np.mean(rms_diff / rms_clean))


def calculate_rrmse_spectral(clean, denoised):
    """
    Calculate Relative Root Mean Square Error in the SPECTRAL domain (RRMSEs).
    Converts both signals to frequency domain via FFT magnitude, then computes RRMSE.
    Formula: RRMSEs = RMS(|FFT(clean)| - |FFT(denoised)|) / RMS(|FFT(clean)|)
    Works on batches: input shape [Batch, Time] or 1D arrays.
    """
    if clean.ndim == 1:
        clean    = clean[np.newaxis, :]
        denoised = denoised[np.newaxis, :]

    # FFT magnitude spectrum
    clean_fft    = np.abs(np.fft.rfft(clean,    axis=-1))
    denoised_fft = np.abs(np.fft.rfft(denoised, axis=-1))

    rms_diff  = np.sqrt(np.mean((clean_fft - denoised_fft) ** 2, axis=-1))
    rms_clean = np.sqrt(np.mean(clean_fft ** 2, axis=-1))

    rms_clean = np.where(rms_clean == 0, 1e-10, rms_clean)

    return float(np.mean(rms_diff / rms_clean))


def calculate_cc(clean, denoised):
    """
    Calculate Pearson Correlation Coefficient (CC) between clean and denoised signals.
    Works on batches: input shape [Batch, Time] or 1D arrays.
    """
    if clean.ndim == 1:
        clean    = clean[np.newaxis, :]
        denoised = denoised[np.newaxis, :]

    batch_size = clean.shape[0]
    ccs = np.zeros(batch_size)

    for i in range(batch_size):
        c = clean[i].flatten()
        d = denoised[i].flatten()
        # Pearson r requires non-zero std
        if np.std(c) > 0 and np.std(d) > 0:
            ccs[i], _ = pearsonr(c, d)
        else:
            ccs[i] = 0.0

    return float(np.mean(ccs))
