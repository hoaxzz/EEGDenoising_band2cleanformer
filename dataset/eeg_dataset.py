import os
import numpy as np
import torch
from torch.utils.data import Dataset
import sys

# Add project root to python path to import utils
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from preprocessing.band_decomposition import decompose_bands

class EEGDataset(Dataset):
    """
    PyTorch Dataset for EEG Denoising.
    Returns noisy EEG, clean EEG, and band-decomposed noisy EEG signals.
    """
    def __init__(self, noisy_eeg_path, clean_eeg_path, fs=256, decompose=True):
        """
        Args:
            noisy_eeg_path (str): Path to noisy EEG data (.npy).
            clean_eeg_path (str): Path to clean EEG data (.npy).
            fs (int): Sampling frequency of the EEG signals.
            decompose (bool): If True, also return band-decomposed signals.
        """
        self.noisy_data = np.load(noisy_eeg_path)
        self.clean_data = np.load(clean_eeg_path)
        
        min_len = min(len(self.noisy_data), len(self.clean_data))
        self.noisy_data = self.noisy_data[:min_len]
        self.clean_data = self.clean_data[:min_len]
        self.fs = fs
        self.decompose = decompose
        
    def __len__(self):
        return len(self.noisy_data)
        
    def __getitem__(self, idx):
        noisy_signal = self.noisy_data[idx]
        clean_signal = self.clean_data[idx]
        
        # Convert to float32 tensors
        noisy_tensor = torch.tensor(noisy_signal, dtype=torch.float32)
        clean_tensor = torch.tensor(clean_signal, dtype=torch.float32)
        
        if self.decompose:
            # Decompose the noisy signal into bands
            band_dict = decompose_bands(noisy_signal, self.fs)
            
            # Stack bands in order: delta, theta, alpha, beta, gamma, high_freq
            # Shape will be [6, time_steps]
            band_arrays = [
                band_dict['delta'],
                band_dict['theta'],
                band_dict['alpha'],
                band_dict['beta'],
                band_dict['gamma'],
                band_dict['high_freq']
            ]
            bands_tensor = torch.tensor(np.stack(band_arrays), dtype=torch.float32)
            
            return noisy_tensor, clean_tensor, bands_tensor
            
        return noisy_tensor, clean_tensor
