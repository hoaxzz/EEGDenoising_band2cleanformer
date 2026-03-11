import yaml
import os

def load_config(config_path="config.yaml"):
    """
    Load configuration parameters from yaml file.
    """
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config

def create_project_dirs(base_path="."):
    """
    Create all required project directories if they do not exist.
    """
    folders = [
        "data/raw", "data/noisy/noisy_eog", "data/noisy/noisy_emg", "data/splits",
        "checkpoints/cnn", "checkpoints/lstm", "checkpoints/rescnn", "checkpoints/band2cleanformer",
        "results/tables", "results/figures", "results/logs"
    ]
    for folder in folders:
        os.makedirs(os.path.join(base_path, folder), exist_ok=True)
