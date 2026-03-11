import matplotlib.pyplot.subplots as subplots
import matplotlib.pyplot as plt
import os
import numpy as np

def plot_waveform_comparison(clean, noisy, denoised, save_path, epoch_idx=0, fs=256):
    """
    Plot the clean, noisy, and denoised EEG waveforms.
    """
    time = np.arange(len(clean)) / fs
    
    fig, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    
    axs[0].plot(time, clean, color='g', label='Clean EEG')
    axs[0].set_ylabel('Amplitude')
    axs[0].legend(loc='upper right')
    axs[0].grid(True)
    
    axs[1].plot(time, noisy, color='r', label='Noisy EEG')
    axs[1].set_ylabel('Amplitude')
    axs[1].legend(loc='upper right')
    axs[1].grid(True)
    
    axs[2].plot(time, denoised, color='b', label='Denoised EEG')
    axs[2].set_xlabel('Time (s)')
    axs[2].set_ylabel('Amplitude')
    axs[2].legend(loc='upper right')
    axs[2].grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
