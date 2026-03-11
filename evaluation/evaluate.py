import torch
import numpy as np
import os
import sys

# Add project root to python path to import modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evaluation.metrics import calculate_rrmse, calculate_cc
from evaluation.snr_evaluation import calculate_snr_improvement

def evaluate_model(model, dataloader, device, is_band2cleanformer=False):
    """
    Evaluate the model on a given dataloader and return evaluation metrics.
    """
    model.eval()
    
    all_clean = []
    all_noisy = []
    all_denoised = []
    
    with torch.no_grad():
        for batch_data in dataloader:
            if is_band2cleanformer:
                noisy_eeg, clean_eeg, bands_eeg = batch_data
                inputs = bands_eeg.to(device)
            else:
                noisy_eeg, clean_eeg = batch_data[:2]
                inputs = noisy_eeg.to(device)
                
            outputs = model(inputs)
            
            all_clean.append(clean_eeg.cpu().numpy())
            all_noisy.append(noisy_eeg.cpu().numpy())
            all_denoised.append(outputs.cpu().numpy())
            
    # Concatenate all batches
    all_clean = np.concatenate(all_clean, axis=0)
    all_noisy = np.concatenate(all_noisy, axis=0)
    all_denoised = np.concatenate(all_denoised, axis=0)
    
    # Calculate metrics
    rrmse = calculate_rrmse(all_clean, all_denoised)
    cc = calculate_cc(all_clean, all_denoised)
    snr_imp = calculate_snr_improvement(all_clean, all_noisy, all_denoised)
    
    metrics = {
        'RRMSE': rrmse,
        'CC': cc,
        'SNR_Improvement': snr_imp
    }
    
    return metrics, (all_noisy, all_clean, all_denoised)
