import os
import torch
from torch.utils.data import DataLoader, Subset
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataset.eeg_dataset import EEGDataset
from models.rescnn import ResCNNBaseline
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


def run_rescnn_experiment(config_path="config.yaml"):
    config = load_config(config_path)
    set_seed(config['experiments']['seed'])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clean_path = os.path.join(config['dataset']['raw_dir'], "EEG_all_epochs.npy")

    for artifact_type in config['noise']['artifact_types']:
        # Use the correct sampling frequency per artifact type (paper: EOG=256, EMG=512)
        fs = config['band_decomposition']['fs_eog'] if artifact_type == 'eog' \
             else config['band_decomposition']['fs_emg']

        noisy_path = os.path.join(
            config['dataset']['noisy_dir'],
            f"noisy_{artifact_type}/noisy_{artifact_type}_epochs.npy"
        )

        # ResCNN baseline receives raw noisy signal (not band-decomposed)
        dataset = EEGDataset(noisy_path, clean_path, fs=fs, decompose=False)

        # Fixed 70/20/10 train/val/test split (as per paper)
        train_idx, val_idx, _ = get_splits(
            len(dataset),
            train_ratio=0.7,
            val_ratio=0.2,
            seed=config['experiments']['seed']
        )
        train_dataset = Subset(dataset, train_idx)
        val_dataset   = Subset(dataset, val_idx)

        model_name = f"rescnn_{artifact_type}"
        print(f"\n--- Starting ResCNN training for {artifact_type.upper()} ---")
        logger = setup_logger(model_name, f"results/logs/{model_name}_experiment.log")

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

        # ResCNNBaseline: multi-scale parallel branches (kernels 3/5/7 + residual)
        model     = ResCNNBaseline(in_channels=1, channels=64)
        criterion = get_loss_function(config['training']['loss_function'])
        optimizer = torch.optim.Adam(model.parameters(), lr=config['training']['learning_rate'])

        trainer = Trainer(
            model, train_loader, val_loader, criterion, optimizer,
            device, logger, config, model_name=model_name
        )
        trainer.train()
        logger.info(f"Finished ResCNN experiment for {artifact_type.upper()}.")


if __name__ == "__main__":
    run_rescnn_experiment()
