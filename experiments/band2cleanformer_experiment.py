import os
import torch
from torch.utils.data import DataLoader
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataset.eeg_dataset import EEGDataset
from models.band2cleanformer import Band2CleanFormer
from losses.loss_functions import get_loss_function
from training.trainer import Trainer
from utils.helpers import load_config
from utils.seed import set_seed
from utils.logger import setup_logger

def run_band2cleanformer_experiment(config_path="config.yaml"):
    config = load_config(config_path)
    set_seed(config['experiments']['seed'])
    
    logger = setup_logger("b2cf_expr", "results/logs/band2cleanformer_experiment.log")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    noisy_path = os.path.join(config['dataset']['noisy_dir'], "noisy_eog/noisy_eog_epochs.npy")
    clean_path = os.path.join(config['dataset']['raw_dir'], "EEG_all_epochs.npy")
    
    # Must decompose for this model
    dataset = EEGDataset(noisy_path, clean_path, fs=config['band_decomposition']['fs'], decompose=True)
    
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=config['training']['batch_size'], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config['training']['batch_size'], shuffle=False)
    
    model = Band2CleanFormer()
    criterion = get_loss_function(config['training']['loss_function'])
    optimizer = torch.optim.Adam(model.parameters(), lr=config['training']['learning_rate'])
    
    trainer = Trainer(model, train_loader, val_loader, criterion, optimizer, device, logger, config, model_name="band2cleanformer")
    trainer.train()

if __name__ == "__main__":
    run_band2cleanformer_experiment()
