import torch
import numpy as np
import os
import sys

# Add project root to python path to import modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evaluation.metrics import calculate_rrmse, calculate_rrmse_spectral, calculate_cc
from evaluation.snr_evaluation import calculate_snr_improvement


def evaluate_model(model, dataloader, device, use_bands=False):
    """
    Evaluate model on a dataloader and return all paper metrics.

    Args:
        model: Trained PyTorch model.
        dataloader: DataLoader for the evaluation set.
        device: torch.device.
        use_bands (bool): If True, the model expects band-decomposed input
                          (i.e., Band2CleanFormer). Otherwise expects raw noisy signal.
    Returns:
        metrics (dict): {'RRMSEt', 'RRMSEs', 'CC', 'SNR_Improvement'}
        arrays (tuple): (all_noisy, all_clean, all_denoised) as numpy arrays.
    """
    model.eval()

    all_clean    = []
    all_noisy    = []
    all_denoised = []

    with torch.no_grad():
        for batch_data in dataloader:
            if use_bands:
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
    all_clean    = np.concatenate(all_clean,    axis=0)
    all_noisy    = np.concatenate(all_noisy,    axis=0)
    all_denoised = np.concatenate(all_denoised, axis=0)

    # Calculate all metrics as per paper
    rrmse_t  = calculate_rrmse(all_clean, all_denoised)
    rrmse_s  = calculate_rrmse_spectral(all_clean, all_denoised)
    cc       = calculate_cc(all_clean, all_denoised)
    snr_imp  = calculate_snr_improvement(all_clean, all_noisy, all_denoised)

    metrics = {
        'RRMSEt':          rrmse_t,
        'RRMSEs':          rrmse_s,
        'CC':              cc,
        'SNR_Improvement': snr_imp,
    }

    return metrics, (all_noisy, all_clean, all_denoised)
