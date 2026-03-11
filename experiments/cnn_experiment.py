import os
import torch
from torch.utils.data import DataLoader
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataset.eeg_dataset import EEGDataset
from models.cnn import CNNBaseline
from losses.loss_functions import get_loss_function
from training.trainer import Trainer
from utils.helpers import load_config
from utils.seed import set_seed
from utils.logger import setup_logger

def run_cnn_experiment(config_path="config.yaml"):
    config = load_config(config_path)
    set_seed(config['experiments']['seed'])
    
    logger = setup_logger("cnn_expr", "results/logs/cnn_experiment.log")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Using noisy EOG as default for experiment examples
    noisy_path = os.path.join(config['dataset']['noisy_dir'], "noisy_eog/noisy_eog_epochs.npy")
    clean_path = os.path.join(config['dataset']['raw_dir'], "EEG_all_epochs.npy")
    
    # We would typically have train/val arrays. Here we use the whole dataset for demo or
    # pseudo-split if the user has `train.npy`, `val.npy` in splits_dir.
    # Assuming splits_dir has indices or using simple slice.
    dataset = EEGDataset(noisy_path, clean_path, decompose=False)
    
    # Simple split
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=config['training']['batch_size'], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config['training']['batch_size'], shuffle=False)
    
    model = CNNBaseline()
    criterion = get_loss_function(config['training']['loss_function'])
    optimizer = torch.optim.Adam(model.parameters(), lr=config['training']['learning_rate'])
    
    trainer = Trainer(model, train_loader, val_loader, criterion, optimizer, device, logger, config, model_name="cnn")
    trainer.train()

if __name__ == "__main__":
    run_cnn_experiment()
