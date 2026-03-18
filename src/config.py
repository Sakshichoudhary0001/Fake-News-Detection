"""
Configuration settings for Fake News Detection Project
Novel Algorithm: HGNN-BERT (Hybrid Graph Neural Network with BERT)
"""

import os
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class DataConfig:
    """Data configuration settings"""
    raw_data_path: str = "../data/raw"
    processed_data_path: str = "../data/processed"
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    max_seq_length: int = 512
    random_seed: int = 42


@dataclass
class ModelConfig:
    """Model configuration settings"""
    # BERT configuration
    bert_model_name: str = "bert-base-uncased"
    bert_hidden_size: int = 768
    bert_dropout: float = 0.1
    freeze_bert_layers: int = 6  # Freeze first N layers
    
    # GNN configuration
    gnn_hidden_dim: int = 256
    gnn_output_dim: int = 128
    gnn_num_layers: int = 3
    gnn_heads: int = 4  # For GAT
    gnn_dropout: float = 0.2
    
    # Fusion configuration
    fusion_hidden_dim: int = 256
    fusion_dropout: float = 0.3
    num_classes: int = 2  # Fake/Real
    
    # Feature dimensions
    user_feature_dim: int = 32
    temporal_feature_dim: int = 16


@dataclass
class TrainingConfig:
    """Training configuration settings"""
    batch_size: int = 32
    learning_rate: float = 2e-5
    bert_learning_rate: float = 2e-5
    gnn_learning_rate: float = 1e-3
    weight_decay: float = 0.01
    num_epochs: int = 50
    patience: int = 10  # Early stopping patience
    warmup_steps: int = 500
    gradient_accumulation_steps: int = 2
    max_grad_norm: float = 1.0
    
    # Cross-validation
    n_folds: int = 5
    
    # Checkpointing
    save_best_only: bool = True
    checkpoint_dir: str = "../models/checkpoints"


@dataclass
class EvaluationConfig:
    """Evaluation configuration settings"""
    metrics: List[str] = field(default_factory=lambda: [
        "accuracy", "precision", "recall", "f1_score", 
        "auc_roc", "confusion_matrix"
    ])
    visualization_dir: str = "../results/visualizations"
    results_dir: str = "../results"


@dataclass
class Config:
    """Main configuration class"""
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    
    # Device configuration
    device: str = "cuda"  # Will be updated based on availability
    
    # Experiment name
    experiment_name: str = "HGNN_BERT_FakeNews"
    
    def __post_init__(self):
        """Post initialization setup"""
        import torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Create directories
        os.makedirs(self.data.processed_data_path, exist_ok=True)
        os.makedirs(self.training.checkpoint_dir, exist_ok=True)
        os.makedirs(self.evaluation.visualization_dir, exist_ok=True)
        os.makedirs(self.evaluation.results_dir, exist_ok=True)


def get_config() -> Config:
    """Get default configuration"""
    return Config()


if __name__ == "__main__":
    config = get_config()
    print(f"Device: {config.device}")
    print(f"Experiment: {config.experiment_name}")
