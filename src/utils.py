"""
Utility functions for Fake News Detection project
"""

import os
import json
import pickle
import logging
from typing import Any, Dict, List, Optional
from datetime import datetime

import torch
import numpy as np


def setup_logging(log_dir: str = "../logs", level: int = logging.INFO) -> logging.Logger:
    """Setup logging configuration"""
    os.makedirs(log_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"training_{timestamp}.log")
    
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    
    return logging.getLogger(__name__)


def save_json(data: Dict, filepath: str):
    """Save dictionary to JSON file"""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_json(filepath: str) -> Dict:
    """Load dictionary from JSON file"""
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def save_pickle(obj: Any, filepath: str):
    """Save object to pickle file"""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'wb') as f:
        pickle.dump(obj, f)


def load_pickle(filepath: str) -> Any:
    """Load object from pickle file"""
    with open(filepath, 'rb') as f:
        return pickle.load(f)


def count_parameters(model: torch.nn.Module) -> Dict[str, int]:
    """Count model parameters"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return {
        'total': total,
        'trainable': trainable,
        'frozen': total - trainable
    }


def get_device() -> torch.device:
    """Get available device"""
    if torch.cuda.is_available():
        return torch.device('cuda')
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')
    else:
        return torch.device('cpu')


def format_metrics(metrics: Dict[str, float]) -> str:
    """Format metrics dictionary for printing"""
    return " | ".join([f"{k}: {v:.4f}" for k, v in metrics.items()])


def create_experiment_dir(base_dir: str = "../experiments") -> str:
    """Create directory for new experiment"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_dir = os.path.join(base_dir, f"exp_{timestamp}")
    os.makedirs(exp_dir, exist_ok=True)
    return exp_dir


class MetricsTracker:
    """Track and log metrics during training"""
    
    def __init__(self):
        self.metrics = {}
        self.history = []
    
    def update(self, **kwargs):
        """Update current metrics"""
        self.metrics.update(kwargs)
    
    def log_epoch(self, epoch: int):
        """Log metrics for current epoch"""
        record = {'epoch': epoch, **self.metrics}
        self.history.append(record)
        self.metrics = {}
    
    def get_best(self, metric: str, mode: str = 'max') -> Dict:
        """Get best metrics based on specified metric"""
        if not self.history:
            return {}
        
        if mode == 'max':
            best = max(self.history, key=lambda x: x.get(metric, float('-inf')))
        else:
            best = min(self.history, key=lambda x: x.get(metric, float('inf')))
        
        return best
    
    def to_dataframe(self):
        """Convert history to pandas DataFrame"""
        import pandas as pd
        return pd.DataFrame(self.history)
    
    def save(self, filepath: str):
        """Save history to file"""
        save_json({'history': self.history}, filepath)
    
    def load(self, filepath: str):
        """Load history from file"""
        data = load_json(filepath)
        self.history = data.get('history', [])


class EarlyStopper:
    """Early stopping utility"""
    
    def __init__(self, patience: int = 10, min_delta: float = 0.001, mode: str = 'max'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
    
    def __call__(self, score: float) -> bool:
        if self.best_score is None:
            self.best_score = score
            return False
        
        if self.mode == 'max':
            improved = score > self.best_score + self.min_delta
        else:
            improved = score < self.best_score - self.min_delta
        
        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        
        return self.early_stop


def print_model_summary(model: torch.nn.Module, input_shape: tuple = None):
    """Print model summary"""
    print("\n" + "="*60)
    print("MODEL SUMMARY")
    print("="*60)
    
    params = count_parameters(model)
    print(f"Total Parameters: {params['total']:,}")
    print(f"Trainable Parameters: {params['trainable']:,}")
    print(f"Frozen Parameters: {params['frozen']:,}")
    
    print("\n" + "-"*60)
    print("Layer-wise Parameters:")
    print("-"*60)
    
    for name, module in model.named_children():
        module_params = sum(p.numel() for p in module.parameters())
        print(f"  {name}: {module_params:,}")
    
    print("="*60 + "\n")


def seed_everything(seed: int = 42):
    """Set all random seeds for reproducibility"""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)


if __name__ == "__main__":
    # Test utilities
    print("Testing utilities...")
    
    # Test device detection
    device = get_device()
    print(f"Device: {device}")
    
    # Test metrics tracker
    tracker = MetricsTracker()
    tracker.update(loss=0.5, accuracy=0.8)
    tracker.log_epoch(1)
    tracker.update(loss=0.3, accuracy=0.9)
    tracker.log_epoch(2)
    
    print(f"Best metrics: {tracker.get_best('accuracy')}")
    
    # Test early stopper
    stopper = EarlyStopper(patience=3)
    scores = [0.5, 0.6, 0.55, 0.54, 0.53, 0.52]
    for i, score in enumerate(scores):
        if stopper(score):
            print(f"Early stopping at iteration {i}")
            break
    
    print("\nUtilities test completed!")
