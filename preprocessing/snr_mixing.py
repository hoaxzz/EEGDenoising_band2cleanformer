import numpy as np

def calculate_rms(signal):
    """
    Calculate Root Mean Square (RMS) of a signal.
    """
    return np.sqrt(np.mean(signal**2))

def snr_mixing(clean_signal, artifact_signal, target_snr):
    """
    Mix clean EEG signal with artifact signal at a specified SNR.
    """
    rms_clean = calculate_rms(clean_signal)
    rms_artifact = calculate_rms(artifact_signal)
    
    if rms_artifact == 0.0:
        return clean_signal
    
    lambda_val = rms_clean / (10 ** (target_snr / 20.0) * rms_artifact)
    
    noisy_signal = clean_signal + lambda_val * artifact_signal
    return noisy_signal

def generate_random_snr(snr_levels):
    """Select a random SNR from the provided list."""
    return np.random.choice(snr_levels)
