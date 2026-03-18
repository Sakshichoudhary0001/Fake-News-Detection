"""
HGNN-BERT: Hybrid Graph Neural Network with BERT for Fake News Detection

Main entry point for the fake news detection system.
This script orchestrates the complete pipeline including:
- Data loading and preprocessing
- Model training and evaluation
- Baseline comparison
- Visualization generation

Usage:
    python main.py --mode train
    python main.py --mode evaluate
    python main.py --mode compare
    python main.py --mode all
"""

import os
import sys
import argparse
import json
from datetime import datetime

import torch
import numpy as np
import random

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import Config, get_config
from data_preprocessing import DataLoader as FakeNewsDataLoader
from proposed_model import HGNN_BERT, create_model
from train import Trainer, KFoldTrainer
from visualizations import Visualizer, generate_sample_visualizations
from comparative_analysis import ComparativeAnalysis, run_comparative_study


def set_seed(seed: int = 42):
    """Set random seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def train_model(config: Config):
    """Train the HGNN-BERT model"""
    print("\n" + "="*60)
    print("TRAINING HGNN-BERT MODEL")
    print("="*60)
    
    # Load data
    data_loader = FakeNewsDataLoader(config)
    df = data_loader.load_dataset("sample")
    df = data_loader.preprocess(df)
    
    train_df, val_df, test_df = data_loader.create_splits(df)
    train_loader, val_loader, test_loader = data_loader.create_dataloaders(
        train_df, val_df, test_df
    )
    
    # Create model
    model = create_model(config)
    print(f"\nModel created with {sum(p.numel() for p in model.parameters()):,} parameters")
    
    # Train
    trainer = Trainer(
        model=model,
        config=config,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader
    )
    
    history = trainer.train()
    
    # Test
    test_results = trainer.test()
    
    # Visualize
    visualizer = Visualizer(config.evaluation.visualization_dir)
    visualizer.plot_training_history(history)
    visualizer.plot_confusion_matrix(
        test_results['labels'],
        test_results['predictions']
    )
    if len(test_results['probabilities']) > 0:
        visualizer.plot_roc_curve(
            test_results['labels'],
            np.array(test_results['probabilities'])
        )
    
    return history, test_results


def train_with_cross_validation(config: Config):
    """Train with K-fold cross-validation"""
    print("\n" + "="*60)
    print(f"{config.training.n_folds}-FOLD CROSS-VALIDATION")
    print("="*60)
    
    # Load data
    data_loader = FakeNewsDataLoader(config)
    df = data_loader.load_dataset("sample")
    df = data_loader.preprocess(df)
    
    # K-fold training
    kfold_trainer = KFoldTrainer(config)
    
    for fold, train_df, val_df in data_loader.get_kfold_splits(df, config.training.n_folds):
        train_loader, val_loader, _ = data_loader.create_dataloaders(
            train_df, val_df, val_df  # Use val as test for fold
        )
        kfold_trainer.train_fold(fold, train_loader, val_loader)
    
    summary = kfold_trainer.get_summary()
    
    # Visualize
    visualizer = Visualizer(config.evaluation.visualization_dir)
    visualizer.plot_cross_validation_results(summary['fold_results'])
    
    return summary


def run_comparison(config: Config):
    """Run comparative analysis with baselines"""
    print("\n" + "="*60)
    print("COMPARATIVE ANALYSIS")
    print("="*60)
    
    return run_comparative_study()


def generate_visualizations(config: Config):
    """Generate all visualizations"""
    print("\n" + "="*60)
    print("GENERATING VISUALIZATIONS")
    print("="*60)
    
    generate_sample_visualizations()
    
    visualizer = Visualizer(config.evaluation.visualization_dir)
    visualizer.plot_architecture_diagram()
    
    print(f"\nVisualizations saved to: {config.evaluation.visualization_dir}")


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description="HGNN-BERT: Fake News Detection System"
    )
    parser.add_argument(
        '--mode',
        type=str,
        default='all',
        choices=['train', 'cv', 'compare', 'visualize', 'all'],
        help='Mode to run: train, cv (cross-validation), compare, visualize, or all'
    )
    parser.add_argument(
        '--epochs',
        type=int,
        default=None,
        help='Number of training epochs'
    )
    parser.add_argument(
        '--batch_size',
        type=int,
        default=None,
        help='Batch size for training'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed'
    )
    
    args = parser.parse_args()
    
    # Set seed
    set_seed(args.seed)
    
    # Get config
    config = get_config()
    
    # Update config with command line args
    if args.epochs:
        config.training.num_epochs = args.epochs
    if args.batch_size:
        config.training.batch_size = args.batch_size
    
    print("\n" + "="*60)
    print("HGNN-BERT: FAKE NEWS DETECTION SYSTEM")
    print("="*60)
    print(f"\nConfiguration:")
    print(f"  Device: {config.device}")
    print(f"  Mode: {args.mode}")
    print(f"  Epochs: {config.training.num_epochs}")
    print(f"  Batch Size: {config.training.batch_size}")
    print(f"  Seed: {args.seed}")
    
    # Run selected mode
    if args.mode == 'train':
        train_model(config)
    
    elif args.mode == 'cv':
        train_with_cross_validation(config)
    
    elif args.mode == 'compare':
        run_comparison(config)
    
    elif args.mode == 'visualize':
        generate_visualizations(config)
    
    elif args.mode == 'all':
        # Run everything
        print("\nRunning complete pipeline...")
        
        # Train
        history, test_results = train_model(config)
        
        # Compare
        comparison_results = run_comparison(config)
        
        # Visualize
        generate_visualizations(config)
        
        print("\n" + "="*60)
        print("PIPELINE COMPLETED SUCCESSFULLY!")
        print("="*60)
    
    print("\nDone!")


if __name__ == "__main__":
    main()
