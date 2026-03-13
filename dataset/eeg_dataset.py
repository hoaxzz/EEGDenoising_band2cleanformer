import os
import numpy as np
import torch
from torch.utils.data import Dataset
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from preprocessing.band_decomposition import decompose_bands


class EEGDataset(Dataset):
    """
    PyTorch Dataset for EEG Denoising.
    Supports both raw signal input (for CNN/LSTM/ResCNN baselines) and
    band-decomposed input (for Band2CleanFormer).

    Args:
        noisy_eeg_path (str): Path to noisy EEG data (.npy), shape [N, Time].
        clean_eeg_path (str): Path to clean EEG data (.npy), shape [N, Time].
        fs (int): Sampling frequency. Use 256 for EOG, 512 for EMG.
        decompose (bool): If True, also return band-decomposed noisy signal.
    """
    def __init__(self, noisy_eeg_path, clean_eeg_path, fs=256, decompose=True):
        self.noisy_data = np.load(noisy_eeg_path)
        self.clean_data = np.load(clean_eeg_path)

        # Align lengths in case of data count mismatch
        min_len = min(len(self.noisy_data), len(self.clean_data))
        self.noisy_data = self.noisy_data[:min_len]
        self.clean_data = self.clean_data[:min_len]

        self.fs        = fs
        self.decompose = decompose

    def __len__(self):
        return len(self.noisy_data)

    def __getitem__(self, idx):
        noisy_signal = self.noisy_data[idx]   # [Time]
        clean_signal = self.clean_data[idx]   # [Time]

        noisy_tensor = torch.tensor(noisy_signal, dtype=torch.float32)
        clean_tensor = torch.tensor(clean_signal, dtype=torch.float32)

        if self.decompose:
            # Decompose noisy signal using the correct fs for this artifact type.
            # The high_freq band upper limit is auto-set to fs/2 inside decompose_bands.
            band_dict = decompose_bands(noisy_signal, self.fs)

            # Stack bands in the fixed order expected by Band2CleanFormer
            band_arrays = [
                band_dict['delta'],
                band_dict['theta'],
                band_dict['alpha'],
                band_dict['beta'],
                band_dict['gamma'],
                band_dict['high_freq'],
            ]
            bands_tensor = torch.tensor(np.stack(band_arrays), dtype=torch.float32)
            # bands_tensor shape: [6, Time]
            return noisy_tensor, clean_tensor, bands_tensor

        return noisy_tensor, clean_tensor
