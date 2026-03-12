import argparse
import sys
import os

from utils.helpers import create_project_dirs
from preprocessing.generate_noisy import prepare_noisy_dataset
from experiments.cnn_experiment import run_cnn_experiment
from experiments.lstm_experiment import run_lstm_experiment
from experiments.rescnn_experiment import run_rescnn_experiment
from experiments.band2cleanformer_experiment import run_band2cleanformer_experiment

def main():
    parser = argparse.ArgumentParser(description="EEG Denoising with Band2CleanFormer")
    parser.add_argument('--action', type=str, required=True, 
                        choices=['setup', 'prep_data', 'train_cnn', 'train_lstm', 'train_rescnn', 'train_b2cf', 'train_all', 'evaluate'],
                        help="Action to perform")
    parser.add_argument('--config', type=str, default="config.yaml", help="Path to config file")
                        
    args = parser.parse_args()
    
    if args.action == 'setup':
        print("Creating project directories...")
        create_project_dirs()
        print("Done. Please ensure raw dataset is placed in data/raw/")
        
    elif args.action == 'prep_data':
        print("Preparing noisy dataset from raw data...")
        prepare_noisy_dataset(args.config)
        print("Data preparation complete.")
        
    elif args.action == 'train_cnn':
        print("Starting CNN Baseline training...")
        run_cnn_experiment(args.config)
        
    elif args.action == 'train_lstm':
        print("Starting LSTM Baseline training...")
        run_lstm_experiment(args.config)
        
    elif args.action == 'train_rescnn':
        print("Starting ResCNN Baseline training...")
        run_rescnn_experiment(args.config)
        
    elif args.action == 'train_b2cf':
        print("Starting Band2CleanFormer training...")
        run_band2cleanformer_experiment(args.config)
        
    elif args.action == 'train_all':
        print("Starting training for all models sequentially...")
        print("--- CNN ---")
        run_cnn_experiment(args.config)
        print("--- LSTM ---")
        run_lstm_experiment(args.config)
        print("--- ResCNN ---")
        run_rescnn_experiment(args.config)
        print("--- Band2CleanFormer ---")
        run_band2cleanformer_experiment(args.config)
        print("All training complete.")
        
    elif args.action == 'evaluate':
        from experiments.evaluate import evaluate_and_visualize
        print("Starting evaluation and visualization generation...")
        evaluate_and_visualize(args.config)

if __name__ == "__main__":
    main()
