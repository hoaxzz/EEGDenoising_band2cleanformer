import os
import torch
from torch.utils.data import DataLoader
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataset.eeg_dataset import EEGDataset
from models.rescnn import ResCNNBaseline
from losses.loss_functions import get_loss_function
from training.trainer import Trainer
from utils.helpers import load_config
from utils.seed import set_seed
from utils.logger import setup_logger

def run_rescnn_experiment(config_path="config.yaml"):
    config = load_config(config_path)
    set_seed(config['experiments']['seed'])
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clean_path = os.path.join(config['dataset']['raw_dir'], "EEG_all_epochs.npy")
    
    for artifact_type in config['noise']['artifact_types']:
        for mode in ['signal', 'band']:
            print(f"\n--- Starting ResCNN training for {artifact_type.upper()} ({mode.upper()}) ---")
            model_name = f"rescnn_{mode}_{artifact_type}"
            logger = setup_logger(model_name, f"results/logs/{model_name}_experiment.log")
            
            noisy_path = os.path.join(config['dataset']['noisy_dir'], f"noisy_{artifact_type}/noisy_{artifact_type}_epochs.npy")
            
            decompose = (mode == 'band')
            dataset = EEGDataset(noisy_path, clean_path, fs=config['band_decomposition']['fs'], decompose=decompose)
            
            train_size = int(0.8 * len(dataset))
            val_size = len(dataset) - train_size
            train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
            
            train_loader = DataLoader(train_dataset, batch_size=config['training']['batch_size'], shuffle=True)
            val_loader = DataLoader(val_dataset, batch_size=config['training']['batch_size'], shuffle=False)
            
            in_channels = 6 if mode == 'band' else 1
            model = ResCNNBaseline(in_channels=in_channels)
            criterion = get_loss_function(config['training']['loss_function'])
            optimizer = torch.optim.Adam(model.parameters(), lr=config['training']['learning_rate'])
            
            trainer = Trainer(model, train_loader, val_loader, criterion, optimizer, device, logger, config, model_name=model_name)
            trainer.train()

if __name__ == "__main__":
    run_rescnn_experiment()
