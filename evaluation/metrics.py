import numpy as np
from scipy.stats import pearsonr

def calculate_rrmse(clean, denoised):
    """
    Calculate Relative Root Mean Square Error (RRMSE).
    RRMSE = RMS(clean - denoised) / RMS(clean)
    """
    rms_diff = np.sqrt(np.mean((clean - denoised)**2, axis=-1))
    rms_clean = np.sqrt(np.mean(clean**2, axis=-1))
    
    # Avoid division by zero
    rms_clean = np.where(rms_clean == 0, 1e-10, rms_clean)
    
    # Return average across the batch
    return np.mean(rms_diff / rms_clean)

def calculate_cc(clean, denoised):
    """
    Calculate Correlation Coefficient (CC).
    """
    # Initialize CC array for batch processing
    if clean.ndim == 1:
        clean = np.expand_dims(clean, axis=0)
        denoised = np.expand_dims(denoised, axis=0)
        
    batch_size = clean.shape[0]
    ccs = np.zeros(batch_size)
    
    for i in range(batch_size):
        # Flatten time series for CC
        c = clean[i].flatten()
        d = denoised[i].flatten()
        
        # Pearson R requires std > 0
        if np.std(c) > 0 and np.std(d) > 0:
            ccs[i], _ = pearsonr(c, d)
        else:
            ccs[i] = 0.0
            
    return np.mean(ccs)
