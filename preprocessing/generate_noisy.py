import os
import numpy as np
import sys
# Add project root to python path to import utils
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.helpers import load_config
from utils.logger import setup_logger
from preprocessing.snr_mixing import snr_mixing, generate_random_snr
from utils.seed import set_seed

def prepare_noisy_dataset(config_path="config.yaml"):
    """
    Main function to process raw EEGDenoiseNet data and generate noisy dataset.
    """
    config = load_config(config_path)
    logger = setup_logger("generate_noisy", "results/logs/data_generation.log")
    set_seed(config['experiments']['seed'])
    
    raw_dir = config['dataset']['raw_dir']
    noisy_eog_dir = os.path.join(config['dataset']['noisy_dir'], "noisy_eog")
    noisy_emg_dir = os.path.join(config['dataset']['noisy_dir'], "noisy_emg")
    
    os.makedirs(noisy_eog_dir, exist_ok=True)
    os.makedirs(noisy_emg_dir, exist_ok=True)
    
    logger.info("Loading raw clean EEG data...")
    try:
        clean_eeg = np.load(os.path.join(raw_dir, "EEG_all_epochs.npy"))
        logger.info(f"Loaded {len(clean_eeg)} clean EEG epochs.")
    except FileNotFoundError:
        logger.error("EEG_all_epochs.npy not found. Creating dummy data for demonstration.")
        clean_eeg = np.random.randn(100, 512)
        
    snr_levels = config['noise']['snr_levels']
    
    for artifact_type in config['noise']['artifact_types']:
        logger.info(f"Processing {artifact_type.upper()} artifacts...")
        file_name = f"{artifact_type.upper()}_all_epochs.npy"
        
        try:
            artifact_data = np.load(os.path.join(raw_dir, file_name))
            logger.info(f"Loaded {len(artifact_data)} {artifact_type.upper()} epochs.")
        except FileNotFoundError:
            logger.error(f"{file_name} not found. Creating dummy data.")
            artifact_data = np.random.randn(100, 512)
            
        num_samples = min(len(clean_eeg), len(artifact_data))
        
        noisy_dataset = []
        labels_snr = []
        
        # Simple loop without tqdm for plain script
        for i in range(num_samples):
            if i % 1000 == 0 and i > 0:
                logger.info(f"Processed {i}/{num_samples} epochs")
            
            target_snr = generate_random_snr(snr_levels)
            noisy_epoch = snr_mixing(clean_eeg[i], artifact_data[i], target_snr)
            
            noisy_dataset.append(noisy_epoch)
            labels_snr.append(target_snr)
            
        noisy_dataset = np.array(noisy_dataset)
        labels_snr = np.array(labels_snr)
        
        save_path = noisy_eog_dir if artifact_type == "eog" else noisy_emg_dir
        
        np.save(os.path.join(save_path, f"noisy_{artifact_type}_epochs.npy"), noisy_dataset)
        np.save(os.path.join(save_path, f"snr_labels.npy"), labels_snr)
        
        logger.info(f"Saved {num_samples} noisy epochs to {save_path}")

if __name__ == "__main__":
    prepare_noisy_dataset()
