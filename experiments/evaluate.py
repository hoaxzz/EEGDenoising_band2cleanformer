import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import sys
from torch.utils.data import DataLoader

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataset.eeg_dataset import EEGDataset
from utils.helpers import load_config
from visualization.plot_signal_comparison import plot_signal_vs_band_comparison
from visualization.plot_performance_metrics import plot_performance_metrics_stack
from visualization.plot_errors import plot_error_comparisons

# Import models
from models.cnn import CNNBaseline
from models.lstm import LSTMBaseline
from models.rescnn import ResCNNBaseline
from models.band2cleanformer import Band2CleanFormer

def evaluate_and_visualize(config_path="config.yaml"):
    """
    Evaluates trained models and generates the paper-specific visualizations.
    """
    config = load_config(config_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print("This script provides the blueprint for generating the paper's figures.")
    print("Ensure you have completed training for all models across all SNR levels before relying on the numerical outputs.")
    
    # 1. Provide a functional example for Signal Comparison (e.g. Fig 14, 21)
    artifact_type = "eog" # change to emg for Figures 15, 22
    noisy_path = os.path.join(config['dataset']['noisy_dir'], f"noisy_{artifact_type}/noisy_{artifact_type}_epochs.npy")
    clean_path = os.path.join(config['dataset']['raw_dir'], "EEG_all_epochs.npy")
    
    # Try to load datasets
    try:
        dataset_signal = EEGDataset(noisy_path, clean_path, decompose=False)
        fs = config['band_decomposition'][f'fs_{artifact_type}']
        dataset_band = EEGDataset(noisy_path, clean_path, fs=fs, decompose=True)
        
        # Take a single sample to visualize
        sample_idx = 0
        noisy_sig, clean_sig = dataset_signal[sample_idx]
        _, _, bands_sig = dataset_band[sample_idx]
        
        noisy_sig = noisy_sig.unsqueeze(0).to(device)
        bands_sig = bands_sig.unsqueeze(0).to(device)
        
        # Load models (assuming cnn for demonstration)
        cnn_signal = CNNBaseline(in_channels=1).to(device)
        cnn_band = CNNBaseline(in_channels=6).to(device)
        
        # Try loading checkpoints if they exist
        try:
            cnn_signal.load_state_dict(torch.load(f"checkpoints/cnn_signal_{artifact_type}/best_model.pth", weights_only=True)['model_state_dict'])
            cnn_band.load_state_dict(torch.load(f"checkpoints/cnn_band_{artifact_type}/best_model.pth", weights_only=True)['model_state_dict'])
        except Exception as e:
            print(f"Checkpoints not found for visualization, displaying with untrained weights: {e}")
            
        cnn_signal.eval()
        cnn_band.eval()
        
        with torch.no_grad():
            out_signal = cnn_signal(noisy_sig).squeeze().cpu().numpy()
            out_band = cnn_band(bands_sig).squeeze().cpu().numpy()
            
        clean_np = clean_sig.numpy()
        noisy_np = noisy_sig.squeeze().cpu().numpy()
        
        os.makedirs("results/figures", exist_ok=True)
        # Generate Figure 14/17 style plot
        plot_signal_vs_band_comparison(
            clean_np, noisy_np, out_signal, out_band, 
            zoom_start=200, zoom_end=260, 
            save_path=f"results/figures/signal_vs_band_comparison_{artifact_type}.png",
            title=f"CNN Denoising: Band-Specific vs Signal ({artifact_type.upper()})"
        )
        print("Successfully generated Signal Comparison visualization.")
        
    except FileNotFoundError:
        print("Data not found for generating comparison plots.")
        
    # 2. Provide blueprint for Performance Metrics (Fig 11, 12, 19, 20)
    # Generate dummy evaluation metrics to demonstrate the plotting capability
    snr_levels = config['noise']['snr_levels']
    dummy_results = {
        'CNN - Signal': {
            'rrmse_time': np.linspace(0.75, 0.45, len(snr_levels)),
            'rrmse_spec': np.linspace(0.60, 0.50, len(snr_levels)),
            'cc': np.linspace(0.70, 0.85, len(snr_levels))
        },
        'CNN - Band': {
            'rrmse_time': np.linspace(0.50, 0.40, len(snr_levels)),
            'rrmse_spec': np.linspace(0.30, 0.40, len(snr_levels)),
            'cc': np.linspace(0.85, 0.90, len(snr_levels))
        },
        'Band2CleanFormer': {
            'rrmse_time': np.linspace(0.40, 0.25, len(snr_levels)),
            'rrmse_spec': np.linspace(0.25, 0.15, len(snr_levels)),
            'cc': np.linspace(0.92, 0.96, len(snr_levels))
        }
    }
    
    plot_performance_metrics_stack(
        snr_levels, dummy_results, 
        save_path="results/figures/performance_metrics_across_snr.png",
        title_prefix="Performance Comparison"
    )
    print("Successfully generated Performance Metrics stack visualization.")
    
    # 3. Provide blueprint for Error Comparisons (Fig 23, 24)
    # Generate dummy error data
    time_points = 512
    freq_bins = 60
    
    temp_err_baseline = np.abs(np.random.randn(time_points) * 100 + 50)
    temp_err_proposed = np.abs(np.random.randn(time_points) * 40 + 20)
    
    spec_err_baseline = np.abs(np.random.randn(freq_bins) * 2000 + 1000)
    spec_err_proposed = np.abs(np.random.randn(freq_bins) * 800 + 400)
    
    freqs = np.linspace(0, 60, freq_bins) # representing 0-60Hz
    
    plot_error_comparisons(
        [temp_err_baseline, temp_err_proposed], 
         [spec_err_baseline, spec_err_proposed], 
         ['Baseline', 'Band2CleanFormer'], 
         freqs, 
         save_path="results/figures/error_comparisons.png"
    )
    print("Successfully generated Error Comparisons visualization.")
    print("All visualizations saved in 'results/figures/'.")

if __name__ == "__main__":
    evaluate_and_visualize()
