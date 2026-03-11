import numpy as np
from evaluation.metrics import calculate_cc, calculate_rrmse

def calculate_snr(clean, noisy_or_denoised):
    """
    Calculate Signal-to-Noise Ratio (SNR) in dB.
    SNR = 10 * log10( RMS(clean)^2 / RMS(clean - denoised)^2 )
    """
    rms_clean = np.sqrt(np.mean(clean**2, axis=-1))
    rms_noise = np.sqrt(np.mean((clean - noisy_or_denoised)**2, axis=-1))
    
    # Avoid log(0) and division by zero
    rms_clean = np.where(rms_clean == 0, 1e-10, rms_clean)
    rms_noise = np.where(rms_noise == 0, 1e-10, rms_noise)
    
    snr = 10 * np.log10((rms_clean**2) / (rms_noise**2))
    return np.mean(snr)

def calculate_snr_improvement(clean, noisy, denoised):
    """
    Calculate SNR Improvement.
    SNR_imp = SNR(after) - SNR(before)
    """
    snr_before = calculate_snr(clean, noisy)
    snr_after = calculate_snr(clean, denoised)
    
    return snr_after - snr_before
