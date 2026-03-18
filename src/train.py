"""
Training Pipeline for HGNN-BERT Fake News Detection Model
Includes training loop, validation, early stopping, and checkpointing
"""

import os
import time
import json
from typing import Dict, List, Tuple, Optional
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts, OneCycleLR
from torch.cuda.amp import autocast, GradScaler
import numpy as np
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from config import Config, get_config
from proposed_model import HGNN_BERT, HGNNBERTLoss, create_model
from data_preprocessing import DataLoader as FakeNewsDataLoader


class EarlyStopping:
    """Early stopping to prevent overfitting"""
    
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


class Trainer:
    """
    Trainer class for HGNN-BERT model
    """
    
    def __init__(
        self,
        model: nn.Module,
        config: Config,
        train_loader: torch.utils.data.DataLoader,
        val_loader: torch.utils.data.DataLoader,
        test_loader: Optional[torch.utils.data.DataLoader] = None
    ):
        self.model = model.to(config.device)
        self.config = config
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.device = config.device
        
        # Loss function
        self.criterion = HGNNBERTLoss()
        
        # Optimizer with different learning rates
        self.optimizer = self._create_optimizer()
        
        # Learning rate scheduler
        self.scheduler = self._create_scheduler()
        
        # Mixed precision training
        self.scaler = GradScaler() if self.device == 'cuda' else None
        
        # Early stopping
        self.early_stopping = EarlyStopping(
            patience=config.training.patience,
            mode='max'
        )
        
        # Metrics tracking
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'val_f1': [],
            'learning_rate': []
        }
        
        # Best model tracking
        self.best_val_f1 = 0
        self.best_epoch = 0
    
    def _create_optimizer(self) -> optim.Optimizer:
        """Create optimizer with parameter groups"""
        # Different learning rates for BERT and other components
        bert_params = []
        other_params = []
        
        for name, param in self.model.named_parameters():
            if 'bert' in name.lower() and 'text_encoder' in name:
                bert_params.append(param)
            else:
                other_params.append(param)
        
        optimizer = optim.AdamW([
            {'params': bert_params, 'lr': self.config.training.bert_learning_rate},
            {'params': other_params, 'lr': self.config.training.gnn_learning_rate}
        ], weight_decay=self.config.training.weight_decay)
        
        return optimizer
    
    def _create_scheduler(self):
        """Create learning rate scheduler"""
        total_steps = len(self.train_loader) * self.config.training.num_epochs
        
        scheduler = OneCycleLR(
            self.optimizer,
            max_lr=[self.config.training.bert_learning_rate * 10, 
                   self.config.training.gnn_learning_rate * 10],
            total_steps=total_steps,
            pct_start=0.1,
            anneal_strategy='cos'
        )
        
        return scheduler
    
    def train_epoch(self) -> Tuple[float, float]:
        """Train for one epoch"""
        self.model.train()
        
        total_loss = 0
        all_preds = []
        all_labels = []
        
        progress_bar = tqdm(self.train_loader, desc="Training", leave=False)
        
        for batch_idx, batch in enumerate(progress_bar):
            # Move to device
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)
            linguistic_features = batch['linguistic_features'].to(self.device)
            
            # Graph data
            node_features = batch['node_features'].to(self.device)
            edge_index = batch['edge_index'].to(self.device)
            batch_indices = batch['batch'].to(self.device)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass with mixed precision
            if self.scaler and self.device == 'cuda':
                with autocast():
                    outputs = self.model(
                        input_ids, attention_mask, node_features,
                        edge_index, batch_indices, linguistic_features
                    )
                    loss_dict = self.criterion(outputs, labels)
                    loss = loss_dict['total_loss']
                
                # Backward pass
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), 
                    self.config.training.max_grad_norm
                )
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(
                    input_ids, attention_mask, node_features,
                    edge_index, batch_indices, linguistic_features
                )
                loss_dict = self.criterion(outputs, labels)
                loss = loss_dict['total_loss']
                
                # Backward pass
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.training.max_grad_norm
                )
                self.optimizer.step()
            
            # Update scheduler
            self.scheduler.step()
            
            # Track metrics
            total_loss += loss.item()
            preds = outputs['logits'].argmax(dim=-1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())
            
            # Update progress bar
            progress_bar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'lr': f'{self.scheduler.get_last_lr()[0]:.2e}'
            })
        
        avg_loss = total_loss / len(self.train_loader)
        accuracy = accuracy_score(all_labels, all_preds)
        
        return avg_loss, accuracy
    
    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Validate the model"""
        self.model.eval()
        
        total_loss = 0
        all_preds = []
        all_labels = []
        all_probs = []
        
        for batch in tqdm(self.val_loader, desc="Validating", leave=False):
            # Move to device
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)
            linguistic_features = batch['linguistic_features'].to(self.device)
            
            # Graph data
            node_features = batch['node_features'].to(self.device)
            edge_index = batch['edge_index'].to(self.device)
            batch_indices = batch['batch'].to(self.device)
            
            # Forward pass
            outputs = self.model(
                input_ids, attention_mask, node_features,
                edge_index, batch_indices, linguistic_features
            )
            loss_dict = self.criterion(outputs, labels)
            
            total_loss += loss_dict['total_loss'].item()
            
            preds = outputs['logits'].argmax(dim=-1).cpu().numpy()
            probs = outputs['probabilities'].cpu().numpy()
            
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs)
        
        # Calculate metrics
        metrics = {
            'loss': total_loss / len(self.val_loader),
            'accuracy': accuracy_score(all_labels, all_preds),
            'precision': precision_score(all_labels, all_preds, average='weighted'),
            'recall': recall_score(all_labels, all_preds, average='weighted'),
            'f1_score': f1_score(all_labels, all_preds, average='weighted')
        }
        
        return metrics
    
    def save_checkpoint(self, epoch: int, metrics: Dict, is_best: bool = False):
        """Save model checkpoint"""
        checkpoint_dir = self.config.training.checkpoint_dir
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'metrics': metrics,
            'config': self.config,
            'history': self.history
        }
        
        # Save latest
        torch.save(checkpoint, os.path.join(checkpoint_dir, 'latest.pt'))
        
        # Save best
        if is_best:
            torch.save(checkpoint, os.path.join(checkpoint_dir, 'best.pt'))
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.history = checkpoint.get('history', self.history)
        
        return checkpoint['epoch'], checkpoint['metrics']
    
    def train(self, num_epochs: Optional[int] = None):
        """Full training loop"""
        num_epochs = num_epochs or self.config.training.num_epochs
        
        print(f"\n{'='*60}")
        print(f"Starting training on {self.device}")
        print(f"Epochs: {num_epochs}")
        print(f"Batch size: {self.config.training.batch_size}")
        print(f"{'='*60}\n")
        
        start_time = time.time()
        
        for epoch in range(1, num_epochs + 1):
            epoch_start = time.time()
            
            # Train
            train_loss, train_acc = self.train_epoch()
            
            # Validate
            val_metrics = self.validate()
            
            # Update history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['val_acc'].append(val_metrics['accuracy'])
            self.history['val_f1'].append(val_metrics['f1_score'])
            self.history['learning_rate'].append(self.scheduler.get_last_lr()[0])
            
            epoch_time = time.time() - epoch_start
            
            # Check if best model
            is_best = val_metrics['f1_score'] > self.best_val_f1
            if is_best:
                self.best_val_f1 = val_metrics['f1_score']
                self.best_epoch = epoch
            
            # Save checkpoint
            self.save_checkpoint(epoch, val_metrics, is_best)
            
            # Print progress
            print(f"Epoch {epoch:3d}/{num_epochs} | "
                  f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
                  f"Val Loss: {val_metrics['loss']:.4f} | Val Acc: {val_metrics['accuracy']:.4f} | "
                  f"Val F1: {val_metrics['f1_score']:.4f} | "
                  f"Time: {epoch_time:.1f}s"
                  f"{' *' if is_best else ''}")
            
            # Early stopping
            if self.early_stopping(val_metrics['f1_score']):
                print(f"\nEarly stopping triggered at epoch {epoch}")
                break
        
        total_time = time.time() - start_time
        
        print(f"\n{'='*60}")
        print(f"Training completed in {total_time/60:.1f} minutes")
        print(f"Best validation F1: {self.best_val_f1:.4f} at epoch {self.best_epoch}")
        print(f"{'='*60}")
        
        return self.history
    
    @torch.no_grad()
    def test(self) -> Dict[str, float]:
        """Test the model"""
        if self.test_loader is None:
            print("No test loader provided")
            return {}
        
        # Load best model
        best_checkpoint = os.path.join(self.config.training.checkpoint_dir, 'best.pt')
        if os.path.exists(best_checkpoint):
            self.load_checkpoint(best_checkpoint)
        
        self.model.eval()
        
        all_preds = []
        all_labels = []
        all_probs = []
        
        for batch in tqdm(self.test_loader, desc="Testing"):
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)
            linguistic_features = batch['linguistic_features'].to(self.device)
            node_features = batch['node_features'].to(self.device)
            edge_index = batch['edge_index'].to(self.device)
            batch_indices = batch['batch'].to(self.device)
            
            outputs = self.model(
                input_ids, attention_mask, node_features,
                edge_index, batch_indices, linguistic_features
            )
            
            all_preds.extend(outputs['logits'].argmax(dim=-1).cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(outputs['probabilities'].cpu().numpy())
        
        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(all_labels, all_preds),
            'precision': precision_score(all_labels, all_preds, average='weighted'),
            'recall': recall_score(all_labels, all_preds, average='weighted'),
            'f1_score': f1_score(all_labels, all_preds, average='weighted')
        }
        
        print("\n" + "="*40)
        print("Test Results")
        print("="*40)
        for metric, value in metrics.items():
            print(f"{metric:15s}: {value:.4f}")
        print("="*40)
        
        return {
            'metrics': metrics,
            'predictions': all_preds,
            'labels': all_labels,
            'probabilities': all_probs
        }


class KFoldTrainer:
    """K-Fold Cross-Validation Trainer"""
    
    def __init__(self, config: Config):
        self.config = config
        self.fold_results = []
    
    def train_fold(
        self,
        fold: int,
        train_loader: torch.utils.data.DataLoader,
        val_loader: torch.utils.data.DataLoader
    ) -> Dict:
        """Train single fold"""
        print(f"\n{'='*60}")
        print(f"Training Fold {fold + 1}/{self.config.training.n_folds}")
        print(f"{'='*60}")
        
        # Create fresh model
        model = create_model(self.config)
        
        # Create trainer
        trainer = Trainer(
            model=model,
            config=self.config,
            train_loader=train_loader,
            val_loader=val_loader
        )
        
        # Train
        history = trainer.train()
        
        # Get best validation metrics
        best_idx = np.argmax(history['val_f1'])
        fold_result = {
            'fold': fold,
            'best_epoch': best_idx + 1,
            'val_accuracy': history['val_acc'][best_idx],
            'val_f1': history['val_f1'][best_idx],
            'history': history
        }
        
        self.fold_results.append(fold_result)
        
        return fold_result
    
    def get_summary(self) -> Dict:
        """Get cross-validation summary"""
        if not self.fold_results:
            return {}
        
        accuracies = [r['val_accuracy'] for r in self.fold_results]
        f1_scores = [r['val_f1'] for r in self.fold_results]
        
        summary = {
            'mean_accuracy': np.mean(accuracies),
            'std_accuracy': np.std(accuracies),
            'mean_f1': np.mean(f1_scores),
            'std_f1': np.std(f1_scores),
            'fold_results': self.fold_results
        }
        
        print("\n" + "="*60)
        print("Cross-Validation Summary")
        print("="*60)
        print(f"Mean Accuracy: {summary['mean_accuracy']:.4f} ± {summary['std_accuracy']:.4f}")
        print(f"Mean F1 Score: {summary['mean_f1']:.4f} ± {summary['std_f1']:.4f}")
        print("="*60)
        
        return summary


if __name__ == "__main__":
    # Test training pipeline
    print("Testing Training Pipeline...")
    
    config = get_config()
    config.training.num_epochs = 2  # Quick test
    
    # Create dummy data
    from data_preprocessing import DataLoader as FNDataLoader
    
    data_loader = FNDataLoader(config)
    df = data_loader.load_dataset("sample")
    df = data_loader.preprocess(df)
    train_df, val_df, test_df = data_loader.create_splits(df)
    
    train_loader, val_loader, test_loader = data_loader.create_dataloaders(
        train_df, val_df, test_df
    )
    
    # Create model and trainer
    model = create_model(config)
    trainer = Trainer(model, config, train_loader, val_loader, test_loader)
    
    # Train
    history = trainer.train(num_epochs=2)
    
    # Test
    test_results = trainer.test()
    
    print("\nTraining pipeline test completed!")
