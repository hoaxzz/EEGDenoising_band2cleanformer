import matplotlib.pyplot as plt
import numpy as np
import os

def plot_performance_metrics_stack(snr_levels, results_dict, save_path, title_prefix=""):
    """
    Plots stacked performance metrics (RRMSE Time, RRMSE Spectral, CC) across SNR levels for multiple models.
    Matches the visual style of the reference paper (Figs 11, 12, 19, 20).
    
    Args:
        snr_levels (list or np.ndarray): Range of input SNR levels (e.g., [-7, -6, ... 2])
        results_dict (dict): Nested dictionary structured as:
            {
                'model_name': {
                    'rrmse_time': [val1, val2, ...],
                    'rrmse_spec': [val1, val2, ...],
                    'cc': [val1, val2, ...]
                }, ...
            }
        save_path (str): Filepath to save the figure
        title_prefix (str): Optional prefix for the plot titles
    """
    fig, axs = plt.subplots(3, 1, figsize=(10, 12), sharex=True)
    
    metrics = [
        ('rrmse_time', 'RRMSE (Time Domain) Across SNR Levels', 'RRMSE'),
        ('rrmse_spec', 'RRMSE (Spectral Domain) Across SNR Levels', 'RRMSE'),
        ('cc', 'Correlation Coefficient Across SNR Levels', 'Correlation Coefficient (CC)')
    ]
    
    # Pre-defined markers and colors for consistency
    markers = ['o', 's', '^', 'D', 'v', 'p', '*', 'h']
    
    # Determine the union of all models in the results
    models = list(results_dict.keys())
    
    for ax_idx, (metric_key, title, ylabel) in enumerate(metrics):
        ax = axs[ax_idx]
        for i, model in enumerate(models):
            if metric_key in results_dict[model]:
                ax.plot(snr_levels, results_dict[model][metric_key], 
                        marker=markers[i % len(markers)], label=model, 
                        linewidth=1.5, markersize=5, alpha=0.8)
        
        ax.set_title(f"{title_prefix} {title}".strip(), fontsize=11)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.grid(True, linestyle='--', alpha=0.6)
        
        # Add legend only to the bottom plot or specific plots if it gets crowded
        if ax_idx == 2 or ax_idx == 1:
            ax.legend(loc='lower right', fontsize=8)
        else:
            ax.legend(loc='upper right', fontsize=8)
            
    axs[2].set_xlabel('SNR (dB)', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
