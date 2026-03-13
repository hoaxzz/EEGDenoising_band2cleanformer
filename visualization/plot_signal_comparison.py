import matplotlib.pyplot as plt
import numpy as np

def plot_signal_vs_band_comparison(clean, noisy, signal_denoised, band_denoised, 
                                   zoom_start, zoom_end, save_path, 
                                   title="Model Denoising: Band-Specific vs Signal", fs=256):
    """
    Creates a two-panel plot comparing full-signal and band-specific denoising.
    Top panel: Full signal duration.
    Bottom panel: Zoomed-in region for detailed comparison.
    
    Args:
        clean (np.ndarray): Clean EEG signal.
        noisy (np.ndarray): Contaminated EEG signal.
        signal_denoised (np.ndarray): Signal denoised using full-signal model.
        band_denoised (np.ndarray): Signal denoised using band-specific model.
        zoom_start (int): Start index for the zoomed region.
        zoom_end (int): End index for the zoomed region.
        save_path (str): Path to save the figure.
        title (str): Title of the plot.
        fs (int): Sampling frequency.
    """
    time = np.arange(len(clean))
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
    fig.suptitle(title, fontsize=14)
    
    # Top Panel: Full Signal
    ax1.plot(time, clean, label='Clean', color='blue', linewidth=1.5, alpha=0.8)
    ax1.plot(time, noisy, label='Contaminated', color='lightcoral', linewidth=1.0, alpha=0.5)
    ax1.plot(time, signal_denoised, label='Signal', color='green', linewidth=1.5, alpha=0.8)
    ax1.plot(time, band_denoised, label='Band-specific', color='orange', linewidth=1.5, alpha=0.8)
    
    ax1.set_xlabel('Time Point')
    ax1.set_ylabel('Amplitude')
    ax1.legend(loc='lower left')
    ax1.grid(True, linestyle='--', alpha=0.7)
    
    # Draw a rectangle showing the zoomed region on the top plot
    min_amp = min(np.min(clean), np.min(noisy))
    max_amp = max(np.max(clean), np.max(noisy))
    rect = plt.Rectangle((zoom_start, min_amp), zoom_end - zoom_start, max_amp - min_amp, 
                         fill=False, color='black', linewidth=1.5, alpha=0.5)
    ax1.add_patch(rect)
    
    # Bottom Panel: Zoomed Region
    ax2.plot(time[zoom_start:zoom_end], clean[zoom_start:zoom_end], label='Clean', color='blue', linewidth=2)
    ax2.plot(time[zoom_start:zoom_end], noisy[zoom_start:zoom_end], label='Contaminated', color='lightcoral', linewidth=1.5, alpha=0.5)
    ax2.plot(time[zoom_start:zoom_end], signal_denoised[zoom_start:zoom_end], label='Signal', color='green', linewidth=2)
    ax2.plot(time[zoom_start:zoom_end], band_denoised[zoom_start:zoom_end], label='Band-specific', color='orange', linewidth=2)
    
    ax2.set_title(f'Zoomed Comparison: Band-Specific vs Signal Denoising (Time {zoom_start}-{zoom_end})')
    ax2.set_xlabel('Time Point')
    ax2.set_ylabel('Amplitude')
    ax2.legend(loc='upper right')
    ax2.grid(True, linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
