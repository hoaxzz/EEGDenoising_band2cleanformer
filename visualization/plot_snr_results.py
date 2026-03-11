import matplotlib.pyplot as plt
import os
import numpy as np

def plot_snr_improvements(models, snr_levels, improvements, save_path):
    """
    Plot SNR Improvement across different input SNR levels for various models.
    
    Args:
        models (list of str): Model names.
        snr_levels (list of float): Input SNR levels.
        improvements (dict): Dictionary mapping model name to list of SNR improvements.
        save_path (str): Filepath to save the plot.
    """
    plt.figure(figsize=(10, 6))
    
    markers = ['o', 's', '^', 'D', 'v', 'p']
    
    for i, model in enumerate(models):
        plt.plot(snr_levels, improvements[model], marker=markers[i % len(markers)], label=model, linewidth=2)
        
    plt.xlabel('Input SNR (dB)')
    plt.ylabel('SNR Improvement (dB)')
    plt.title('SNR Improvement vs. Input SNR')
    plt.grid(True)
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
