import os
import torch
from torch.utils.data import DataLoader, Subset
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataset.eeg_dataset import EEGDataset
from models.band2cleanformer import Band2CleanFormer
from losses.loss_functions import get_loss_function
from training.trainer import Trainer
from utils.helpers import load_config
from utils.seed import set_seed
from utils.logger import setup_logger


def get_splits(n, train_ratio=0.7, val_ratio=0.2, seed=42):
    """Return fixed train/val/test index splits (70/20/10) as per paper."""
    rng = __import__('numpy').random.RandomState(seed)
    idx = rng.permutation(n)
    n_train = int(n * train_ratio)
    n_val   = int(n * val_ratio)
    return idx[:n_train], idx[n_train:n_train + n_val], idx[n_train + n_val:]


def run_band2cleanformer_experiment(config_path="config.yaml"):
    config = load_config(config_path)
    set_seed(config['experiments']['seed'])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clean_path = os.path.join(config['dataset']['raw_dir'], "EEG_all_epochs.npy")

    for artifact_type in config['noise']['artifact_types']:
        print(f"\n--- Starting Band2CleanFormer training for {artifact_type.upper()} ---")
        logger = setup_logger(
            f"b2cf_{artifact_type}",
            f"results/logs/band2cleanformer_{artifact_type}_experiment.log"
        )

        # Use the correct sampling frequency per artifact type (paper: EOG=256, EMG=512)
        fs = config['band_decomposition']['fs_eog'] if artifact_type == 'eog' \
             else config['band_decomposition']['fs_emg']

        noisy_path = os.path.join(
            config['dataset']['noisy_dir'],
            f"noisy_{artifact_type}/noisy_{artifact_type}_epochs.npy"
        )

        # Band2CleanFormer always requires band-decomposed input
        dataset = EEGDataset(noisy_path, clean_path, fs=fs, decompose=True)

        # Fixed 70/20/10 train/val/test split (as per paper)
        train_idx, val_idx, _ = get_splits(
            len(dataset),
            train_ratio=0.7,
            val_ratio=0.2,
            seed=config['experiments']['seed']
        )
        train_dataset = Subset(dataset, train_idx)
        val_dataset   = Subset(dataset, val_idx)

        train_loader = DataLoader(
            train_dataset,
            batch_size=config['training']['batch_size'],
            shuffle=True,
            num_workers=0
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=config['training']['batch_size'],
            shuffle=False,
            num_workers=0
        )

        # Instantiate with paper-specified hyperparameters
        model = Band2CleanFormer(
            num_bands=6,
            cnn_channels=64,
            d_model=64,
            num_heads=4,
            num_transformer_layers=2,
            ff_dim=256
        )
        criterion = get_loss_function(config['training']['loss_function'])
        optimizer = torch.optim.Adam(model.parameters(), lr=config['training']['learning_rate'])

        model_name = f"band2cleanformer_{artifact_type}"
        trainer = Trainer(
            model, train_loader, val_loader, criterion, optimizer,
            device, logger, config, model_name=model_name
        )
        trainer.train()
        logger.info(f"Finished Band2CleanFormer experiment for {artifact_type.upper()}.")


if __name__ == "__main__":
    run_band2cleanformer_experiment()
