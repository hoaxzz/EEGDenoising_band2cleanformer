import matplotlib.pyplot as plt
import numpy as np

def plot_error_comparisons(temporal_errors, spectral_errors, model_names, freqs, save_path):
    """
    Plots Temporal Error Comparison and Spectral Error Comparison (Figs 23, 24).
    
    Args:
        temporal_errors (list of np.ndarray): List of 1D arrays of absolute errors in time domain.
        spectral_errors (list of np.ndarray): List of 1D arrays of magnitude errors in freq domain.
        model_names (list of str): Names corresponding to the error arrays.
        freqs (np.ndarray): Frequency axis values for the spectral error.
        save_path (str): Filepath to save the plot.
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
    
    # Colors suitable for the comparison (e.g. baseline vs proposed)
    colors = ['gray', 'red', 'blue', 'green'][:len(model_names)]
    alphas = [0.5, 0.9, 0.9, 0.9][:len(model_names)] # Make baseline slightly transparent
    
    # Top Panel: Temporal Error
    for err, label, c, a in zip(temporal_errors, model_names, colors, alphas):
        ax1.plot(err, label=label, color=c, alpha=a, linewidth=1.2)
        
    ax1.set_title("Temporal Error Comparison", fontsize=12)
    ax1.set_xlabel("Time Samples")
    ax1.set_ylabel("Absolute Error")
    ax1.legend(loc='upper right')
    ax1.grid(True, linestyle='--', alpha=0.6)
    
    # Bottom Panel: Spectral Error
    for err, label, c, a in zip(spectral_errors, model_names, colors, alphas):
        ax2.plot(freqs, err, label=f"{label} Spectral Error", color=c, alpha=a, linewidth=1.5)
        
    ax2.set_title("Spectral Error Comparison", fontsize=12)
    ax2.set_xlabel("Frequency (Hz)")
    ax2.set_ylabel("Magnitude Error")
    ax2.legend(loc='upper right')
    ax2.grid(True, linestyle='--', alpha=0.6)
    
    # Restrict x-axis for spectral error if it represents up to Nyquist, often just focus on relevant bands
    max_freq_plot = min(60, freqs[-1]) if len(freqs) > 0 else 60
    ax2.set_xlim([0, max_freq_plot]) 
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
