import os
import torch
import numpy as np
import sys

# Add project root to python path to import modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training.train_loop import train_epoch, val_epoch

class Trainer:
    """
    Trainer class to manage the complete training lifecycle for EEG Denoising models.
    """
    def __init__(self, model, train_loader, val_loader, criterion, optimizer, 
                 device, logger, config, model_name="cnn"):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device
        self.logger = logger
        self.config = config
        self.model_name = model_name
        
        # Band2CleanFormer always uses bands. Other baselines might if explicitly marked (e.g. cnn_band).
        self.use_bands = ("band2cleanformer" in model_name.lower()) or ("_band" in model_name.lower())
        
        self.epochs = config['training']['epochs']
        self.checkpoint_dir = f"checkpoints/{model_name}"
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        
        self.best_val_loss = float('inf')
        self.train_losses = []
        self.val_losses = []
        
    def train(self):
        """
        Execute the training process over multiple epochs.
        """
        self.logger.info(f"Starting training for {self.model_name} on {self.device}")
        
        for epoch in range(1, self.epochs + 1):
            train_loss = train_epoch(
                self.model, self.train_loader, self.criterion, self.optimizer, 
                self.device, self.use_bands
            )
            
            val_loss = val_epoch(
                self.model, self.val_loader, self.criterion, self.device, 
                self.use_bands
            )
            
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            
            self.logger.info(f"Epoch {epoch}/{self.epochs} - Train Loss: {train_loss:.6f} - Val Loss: {val_loss:.6f}")
            
            # Save best model
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                model_path = os.path.join(self.checkpoint_dir, "best_model.pth")
                self.save_checkpoint(model_path, epoch, val_loss)
                self.logger.info(f"Saved new best model with Val Loss: {val_loss:.6f}")
                
        # Save training logs/curves
        np.save(os.path.join("results/logs", f"{self.model_name}_train_losses.npy"), np.array(self.train_losses))
        np.save(os.path.join("results/logs", f"{self.model_name}_val_losses.npy"), np.array(self.val_losses))
        self.logger.info("Training complete.")

    def save_checkpoint(self, path, epoch, val_loss):
        """Save a model checkpoint along with optimizer state and metadata."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'val_loss': val_loss,
            'config': self.config
        }
        torch.save(checkpoint, path)

    def load_checkpoint(self, path):
        """Load a saved model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        epoch = checkpoint['epoch']
        val_loss = checkpoint['val_loss']
        self.logger.info(f"Loaded checkpoint from {path} (Epoch {epoch}, Val Loss: {val_loss:.6f})")
        return epoch, val_loss
