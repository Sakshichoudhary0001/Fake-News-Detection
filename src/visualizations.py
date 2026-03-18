"""
Visualization Module for Fake News Detection Analysis
Creates comprehensive visualizations for research paper presentation
"""

import os
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc, precision_recall_curve
from sklearn.manifold import TSNE
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")


class Visualizer:
    """Comprehensive visualization class for fake news detection"""
    
    def __init__(self, save_dir: str = "../results/visualizations"):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        
        # Color schemes
        self.colors = {
            'primary': '#2E86AB',
            'secondary': '#A23B72',
            'success': '#18A558',
            'danger': '#E63946',
            'warning': '#F4A261',
            'info': '#457B9D'
        }
        
        self.model_colors = {
            'HGNN-BERT (Proposed)': '#2E86AB',
            'BERT-Only': '#A23B72',
            'BiLSTM': '#18A558',
            'TextCNN': '#E63946',
            'GNN-Only': '#F4A261',
            'Logistic Regression': '#457B9D',
            'Random Forest': '#8B5CF6',
            'SVM': '#EC4899'
        }
    
    def plot_training_history(
        self,
        history: Dict[str, List],
        title: str = "Training History",
        save_name: str = "training_history.png"
    ):
        """Plot training and validation metrics over epochs"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        epochs = range(1, len(history['train_loss']) + 1)
        
        # Loss
        ax = axes[0, 0]
        ax.plot(epochs, history['train_loss'], 'b-', label='Train Loss', linewidth=2)
        ax.plot(epochs, history['val_loss'], 'r--', label='Val Loss', linewidth=2)
        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel('Loss', fontsize=12)
        ax.set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Accuracy
        ax = axes[0, 1]
        ax.plot(epochs, history['train_acc'], 'b-', label='Train Accuracy', linewidth=2)
        ax.plot(epochs, history['val_acc'], 'r--', label='Val Accuracy', linewidth=2)
        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel('Accuracy', fontsize=12)
        ax.set_title('Training and Validation Accuracy', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # F1 Score
        ax = axes[1, 0]
        ax.plot(epochs, history['val_f1'], 'g-', label='Val F1 Score', linewidth=2, marker='o', markersize=4)
        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel('F1 Score', fontsize=12)
        ax.set_title('Validation F1 Score', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Best epoch marker
        best_epoch = np.argmax(history['val_f1']) + 1
        ax.axvline(x=best_epoch, color='red', linestyle='--', alpha=0.7, label=f'Best: Epoch {best_epoch}')
        
        # Learning Rate
        ax = axes[1, 1]
        if 'learning_rate' in history:
            ax.plot(epochs, history['learning_rate'], 'purple', linewidth=2)
            ax.set_xlabel('Epoch', fontsize=12)
            ax.set_ylabel('Learning Rate', fontsize=12)
            ax.set_title('Learning Rate Schedule', fontsize=14, fontweight='bold')
            ax.set_yscale('log')
        ax.grid(True, alpha=0.3)
        
        plt.suptitle(title, fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, save_name), dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Saved: {save_name}")
    
    def plot_confusion_matrix(
        self,
        y_true: List[int],
        y_pred: List[int],
        class_names: List[str] = ['Real', 'Fake'],
        title: str = "Confusion Matrix",
        save_name: str = "confusion_matrix.png"
    ):
        """Plot confusion matrix heatmap"""
        cm = confusion_matrix(y_true, y_pred)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        
        sns.heatmap(
            cm, 
            annot=True, 
            fmt='d', 
            cmap='Blues',
            xticklabels=class_names,
            yticklabels=class_names,
            ax=ax,
            annot_kws={'size': 16}
        )
        
        ax.set_xlabel('Predicted Label', fontsize=14)
        ax.set_ylabel('True Label', fontsize=14)
        ax.set_title(title, fontsize=16, fontweight='bold')
        
        # Add percentages
        total = cm.sum()
        for i in range(len(class_names)):
            for j in range(len(class_names)):
                percentage = cm[i, j] / total * 100
                ax.text(j + 0.5, i + 0.7, f'({percentage:.1f}%)', 
                       ha='center', va='center', fontsize=10, color='gray')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, save_name), dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Saved: {save_name}")
    
    def plot_roc_curve(
        self,
        y_true: List[int],
        y_probs: np.ndarray,
        model_name: str = "HGNN-BERT",
        save_name: str = "roc_curve.png"
    ):
        """Plot ROC curve"""
        fpr, tpr, _ = roc_curve(y_true, y_probs[:, 1])
        roc_auc = auc(fpr, tpr)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        
        ax.plot(fpr, tpr, color=self.colors['primary'], linewidth=2,
                label=f'{model_name} (AUC = {roc_auc:.3f})')
        ax.plot([0, 1], [0, 1], color='gray', linestyle='--', linewidth=1)
        
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('False Positive Rate', fontsize=14)
        ax.set_ylabel('True Positive Rate', fontsize=14)
        ax.set_title('Receiver Operating Characteristic (ROC) Curve', fontsize=16, fontweight='bold')
        ax.legend(loc='lower right', fontsize=12)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, save_name), dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Saved: {save_name}")
        return roc_auc
    
    def plot_precision_recall_curve(
        self,
        y_true: List[int],
        y_probs: np.ndarray,
        model_name: str = "HGNN-BERT",
        save_name: str = "precision_recall_curve.png"
    ):
        """Plot Precision-Recall curve"""
        precision, recall, _ = precision_recall_curve(y_true, y_probs[:, 1])
        pr_auc = auc(recall, precision)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        
        ax.plot(recall, precision, color=self.colors['secondary'], linewidth=2,
                label=f'{model_name} (AP = {pr_auc:.3f})')
        
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('Recall', fontsize=14)
        ax.set_ylabel('Precision', fontsize=14)
        ax.set_title('Precision-Recall Curve', fontsize=16, fontweight='bold')
        ax.legend(loc='lower left', fontsize=12)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, save_name), dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Saved: {save_name}")
        return pr_auc
    
    def plot_model_comparison(
        self,
        results: Dict[str, Dict[str, float]],
        metrics: List[str] = ['Accuracy', 'Precision', 'Recall', 'F1-Score'],
        save_name: str = "model_comparison.png"
    ):
        """Plot comparison of multiple models"""
        models = list(results.keys())
        n_metrics = len(metrics)
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        x = np.arange(len(models))
        width = 0.2
        
        for i, metric in enumerate(metrics):
            values = [results[m].get(metric.lower().replace('-', '_'), 0) for m in models]
            bars = ax.bar(x + i * width - width * 1.5, values, width, 
                         label=metric, alpha=0.8)
            
            # Add value labels
            for bar, val in zip(bars, values):
                height = bar.get_height()
                ax.annotate(f'{val:.3f}',
                           xy=(bar.get_x() + bar.get_width() / 2, height),
                           xytext=(0, 3), textcoords="offset points",
                           ha='center', va='bottom', fontsize=8, rotation=45)
        
        ax.set_ylabel('Score', fontsize=14)
        ax.set_title('Model Performance Comparison', fontsize=16, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=30, ha='right', fontsize=11)
        ax.legend(loc='upper right')
        ax.set_ylim(0, 1.15)
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, save_name), dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Saved: {save_name}")
    
    def plot_model_comparison_radar(
        self,
        results: Dict[str, Dict[str, float]],
        save_name: str = "model_comparison_radar.png"
    ):
        """Plot radar chart for model comparison"""
        metrics = ['accuracy', 'precision', 'recall', 'f1_score']
        metric_labels = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        
        models = list(results.keys())
        
        # Number of variables
        N = len(metrics)
        
        # Angle for each metric
        angles = [n / float(N) * 2 * np.pi for n in range(N)]
        angles += angles[:1]  # Complete the circle
        
        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))
        
        colors = list(self.model_colors.values())[:len(models)]
        
        for idx, (model, color) in enumerate(zip(models, colors)):
            values = [results[model].get(m, 0) for m in metrics]
            values += values[:1]  # Complete the circle
            
            ax.plot(angles, values, 'o-', linewidth=2, label=model, color=color)
            ax.fill(angles, values, alpha=0.1, color=color)
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metric_labels, fontsize=12)
        ax.set_ylim(0, 1)
        ax.set_title('Model Performance Radar Chart', fontsize=16, fontweight='bold', y=1.08)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, save_name), dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Saved: {save_name}")
    
    def plot_feature_importance(
        self,
        feature_names: List[str],
        importance_scores: List[float],
        top_n: int = 20,
        save_name: str = "feature_importance.png"
    ):
        """Plot feature importance"""
        # Sort by importance
        indices = np.argsort(importance_scores)[::-1][:top_n]
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        y_pos = np.arange(top_n)
        colors = plt.cm.viridis(np.linspace(0.2, 0.8, top_n))
        
        ax.barh(y_pos, [importance_scores[i] for i in indices], color=colors)
        ax.set_yticks(y_pos)
        ax.set_yticklabels([feature_names[i] for i in indices])
        ax.invert_yaxis()
        ax.set_xlabel('Importance Score', fontsize=14)
        ax.set_title(f'Top {top_n} Feature Importance', fontsize=16, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, save_name), dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Saved: {save_name}")
    
    def plot_embedding_visualization(
        self,
        embeddings: np.ndarray,
        labels: List[int],
        method: str = 't-SNE',
        save_name: str = "embedding_visualization.png"
    ):
        """Visualize embeddings using t-SNE"""
        if method.lower() == 't-sne':
            tsne = TSNE(n_components=2, random_state=42, perplexity=30)
            embedded = tsne.fit_transform(embeddings)
        else:
            raise ValueError(f"Unknown method: {method}")
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        scatter = ax.scatter(
            embedded[:, 0], 
            embedded[:, 1], 
            c=labels,
            cmap='coolwarm',
            alpha=0.6,
            s=50
        )
        
        ax.set_xlabel('Dimension 1', fontsize=14)
        ax.set_ylabel('Dimension 2', fontsize=14)
        ax.set_title(f'{method} Visualization of Feature Embeddings', fontsize=16, fontweight='bold')
        
        # Legend
        legend_labels = ['Real News', 'Fake News']
        handles = [plt.scatter([], [], c=color, s=50) for color in ['blue', 'red']]
        ax.legend(handles, legend_labels, loc='upper right', fontsize=12)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, save_name), dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Saved: {save_name}")
    
    def plot_dataset_distribution(
        self,
        df: pd.DataFrame,
        save_name: str = "dataset_distribution.png"
    ):
        """Plot dataset statistics and distribution"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Label distribution
        ax = axes[0, 0]
        label_counts = df['label'].value_counts()
        colors = [self.colors['success'], self.colors['danger']]
        wedges, texts, autotexts = ax.pie(
            label_counts.values, 
            labels=['Real', 'Fake'],
            autopct='%1.1f%%',
            colors=colors,
            explode=(0.02, 0.02),
            shadow=True
        )
        ax.set_title('Label Distribution', fontsize=14, fontweight='bold')
        
        # Word count distribution
        ax = axes[0, 1]
        if 'word_count' in df.columns:
            df['word_count'].hist(ax=ax, bins=50, color=self.colors['primary'], alpha=0.7, edgecolor='black')
        else:
            df['text'].str.split().str.len().hist(ax=ax, bins=50, color=self.colors['primary'], alpha=0.7, edgecolor='black')
        ax.set_xlabel('Word Count', fontsize=12)
        ax.set_ylabel('Frequency', fontsize=12)
        ax.set_title('Text Length Distribution', fontsize=14, fontweight='bold')
        
        # Word count by label
        ax = axes[1, 0]
        if 'word_count' not in df.columns:
            df['word_count'] = df['text'].str.split().str.len()
        sns.boxplot(data=df, x='label', y='word_count', ax=ax, palette=['green', 'red'])
        ax.set_xticklabels(['Real', 'Fake'])
        ax.set_xlabel('Label', fontsize=12)
        ax.set_ylabel('Word Count', fontsize=12)
        ax.set_title('Word Count by Label', fontsize=14, fontweight='bold')
        
        # Dataset split info
        ax = axes[1, 1]
        split_info = {'Train': 0.7, 'Validation': 0.15, 'Test': 0.15}
        ax.bar(split_info.keys(), split_info.values(), color=[self.colors['primary'], self.colors['warning'], self.colors['info']])
        ax.set_ylabel('Proportion', fontsize=12)
        ax.set_title('Dataset Split Ratio', fontsize=14, fontweight='bold')
        ax.set_ylim(0, 1)
        
        for i, (k, v) in enumerate(split_info.items()):
            ax.text(i, v + 0.02, f'{v*100:.0f}%', ha='center', fontsize=12)
        
        plt.suptitle('Dataset Analysis', fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, save_name), dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Saved: {save_name}")
    
    def plot_cross_validation_results(
        self,
        fold_results: List[Dict],
        save_name: str = "cross_validation_results.png"
    ):
        """Plot cross-validation results"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        folds = [r['fold'] + 1 for r in fold_results]
        accuracies = [r['val_accuracy'] for r in fold_results]
        f1_scores = [r['val_f1'] for r in fold_results]
        
        # Accuracy per fold
        ax = axes[0]
        bars = ax.bar(folds, accuracies, color=self.colors['primary'], alpha=0.8, edgecolor='black')
        ax.axhline(y=np.mean(accuracies), color='red', linestyle='--', label=f'Mean: {np.mean(accuracies):.4f}')
        ax.set_xlabel('Fold', fontsize=14)
        ax.set_ylabel('Accuracy', fontsize=14)
        ax.set_title('Accuracy per Fold', fontsize=14, fontweight='bold')
        ax.legend()
        ax.set_xticks(folds)
        
        # F1-Score per fold
        ax = axes[1]
        bars = ax.bar(folds, f1_scores, color=self.colors['secondary'], alpha=0.8, edgecolor='black')
        ax.axhline(y=np.mean(f1_scores), color='red', linestyle='--', label=f'Mean: {np.mean(f1_scores):.4f}')
        ax.set_xlabel('Fold', fontsize=14)
        ax.set_ylabel('F1 Score', fontsize=14)
        ax.set_title('F1 Score per Fold', fontsize=14, fontweight='bold')
        ax.legend()
        ax.set_xticks(folds)
        
        plt.suptitle(f'{len(folds)}-Fold Cross-Validation Results', fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, save_name), dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Saved: {save_name}")
    
    def plot_architecture_diagram(self, save_name: str = "architecture.png"):
        """Create architecture diagram (simplified blocks)"""
        fig, ax = plt.subplots(figsize=(16, 10))
        ax.set_xlim(0, 16)
        ax.set_ylim(0, 10)
        ax.axis('off')
        
        # Define boxes
        boxes = {
            'input_text': (0.5, 7, 2.5, 1.2, 'Input Text', '#E8F4FD'),
            'input_graph': (0.5, 4.5, 2.5, 1.2, 'Propagation\nGraph', '#FDE8E8'),
            'bert': (4, 7, 2.5, 1.2, 'BERT\nEncoder', '#E8FDE8'),
            'gnn': (4, 4.5, 2.5, 1.2, 'GAT\nEncoder', '#FDF8E8'),
            'ling': (4, 2, 2.5, 1.2, 'Linguistic\nFeatures', '#F0E8FD'),
            'fusion': (8, 5.5, 2.5, 1.5, 'Multi-Head\nAttention\nFusion', '#E8FDFD'),
            'classifier': (12, 5.5, 2.5, 1.2, 'Classifier\nHead', '#FDE8F8'),
            'output': (12, 2.5, 2.5, 1.2, 'Fake/Real', '#E8E8FD')
        }
        
        for key, (x, y, w, h, label, color) in boxes.items():
            rect = plt.Rectangle((x, y), w, h, facecolor=color, edgecolor='black', linewidth=2)
            ax.add_patch(rect)
            ax.text(x + w/2, y + h/2, label, ha='center', va='center', fontsize=11, fontweight='bold')
        
        # Draw arrows
        arrows = [
            ((3, 7.6), (4, 7.6)),
            ((3, 5.1), (4, 5.1)),
            ((6.5, 7.2), (8, 6.5)),
            ((6.5, 5.4), (8, 6.0)),
            ((6.5, 2.6), (8, 5.5)),
            ((10.5, 6.25), (12, 6.1)),
            ((13.25, 5.5), (13.25, 3.7))
        ]
        
        for (x1, y1), (x2, y2) in arrows:
            ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                       arrowprops=dict(arrowstyle='->', color='black', lw=2))
        
        ax.set_title('HGNN-BERT Architecture', fontsize=18, fontweight='bold', y=0.98)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, save_name), dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Saved: {save_name}")
    
    def plot_complexity_comparison(
        self,
        complexity_data: Dict[str, Dict[str, float]],
        save_name: str = "complexity_comparison.png"
    ):
        """Plot time and space complexity comparison"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        models = list(complexity_data.keys())
        params = [complexity_data[m].get('parameters', 0) / 1e6 for m in models]
        time_per_sample = [complexity_data[m].get('time_per_sample', 0) * 1000 for m in models]
        
        # Parameters
        ax = axes[0]
        colors = [self.model_colors.get(m, '#333') for m in models]
        bars = ax.bar(models, params, color=colors, alpha=0.8, edgecolor='black')
        ax.set_xlabel('Model', fontsize=12)
        ax.set_ylabel('Parameters (Millions)', fontsize=12)
        ax.set_title('Model Parameters', fontsize=14, fontweight='bold')
        ax.set_xticklabels(models, rotation=30, ha='right')
        
        # Inference time
        ax = axes[1]
        bars = ax.bar(models, time_per_sample, color=colors, alpha=0.8, edgecolor='black')
        ax.set_xlabel('Model', fontsize=12)
        ax.set_ylabel('Time per Sample (ms)', fontsize=12)
        ax.set_title('Inference Time', fontsize=14, fontweight='bold')
        ax.set_xticklabels(models, rotation=30, ha='right')
        
        plt.suptitle('Model Complexity Analysis', fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, save_name), dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Saved: {save_name}")
    
    def generate_all_visualizations(
        self,
        history: Dict,
        test_results: Dict,
        comparison_results: Dict,
        df: pd.DataFrame = None
    ):
        """Generate all visualizations for the paper"""
        print("\n" + "="*50)
        print("Generating All Visualizations")
        print("="*50 + "\n")
        
        # Training history
        self.plot_training_history(history)
        
        # Confusion matrix
        self.plot_confusion_matrix(
            test_results['labels'],
            test_results['predictions']
        )
        
        # ROC curve
        self.plot_roc_curve(
            test_results['labels'],
            np.array(test_results['probabilities'])
        )
        
        # PR curve
        self.plot_precision_recall_curve(
            test_results['labels'],
            np.array(test_results['probabilities'])
        )
        
        # Model comparison
        self.plot_model_comparison(comparison_results)
        self.plot_model_comparison_radar(comparison_results)
        
        # Architecture
        self.plot_architecture_diagram()
        
        # Dataset distribution
        if df is not None:
            self.plot_dataset_distribution(df)
        
        print("\n" + "="*50)
        print("All visualizations generated successfully!")
        print(f"Saved to: {self.save_dir}")
        print("="*50)


def generate_sample_visualizations():
    """Generate sample visualizations for demonstration"""
    print("Generating sample visualizations...")
    
    viz = Visualizer()
    
    # Sample training history
    np.random.seed(42)
    epochs = 50
    history = {
        'train_loss': [1.5 - 0.02*i + np.random.randn()*0.05 for i in range(epochs)],
        'val_loss': [1.4 - 0.015*i + np.random.randn()*0.08 for i in range(epochs)],
        'train_acc': [0.5 + 0.008*i + np.random.randn()*0.02 for i in range(epochs)],
        'val_acc': [0.5 + 0.007*i + np.random.randn()*0.03 for i in range(epochs)],
        'val_f1': [0.48 + 0.008*i + np.random.randn()*0.025 for i in range(epochs)],
        'learning_rate': [2e-5 * (0.95 ** i) for i in range(epochs)]
    }
    
    viz.plot_training_history(history)
    
    # Sample predictions
    n_samples = 200
    y_true = np.random.randint(0, 2, n_samples)
    y_pred = y_true.copy()
    # Add some errors
    error_idx = np.random.choice(n_samples, size=20, replace=False)
    y_pred[error_idx] = 1 - y_pred[error_idx]
    
    y_probs = np.random.rand(n_samples, 2)
    y_probs = y_probs / y_probs.sum(axis=1, keepdims=True)
    
    viz.plot_confusion_matrix(y_true, y_pred)
    viz.plot_roc_curve(y_true, y_probs)
    viz.plot_precision_recall_curve(y_true, y_probs)
    
    # Model comparison
    comparison_results = {
        'HGNN-BERT (Proposed)': {'accuracy': 0.945, 'precision': 0.942, 'recall': 0.948, 'f1_score': 0.945},
        'BERT-Only': {'accuracy': 0.912, 'precision': 0.908, 'recall': 0.915, 'f1_score': 0.911},
        'BiLSTM': {'accuracy': 0.856, 'precision': 0.852, 'recall': 0.861, 'f1_score': 0.856},
        'TextCNN': {'accuracy': 0.834, 'precision': 0.831, 'recall': 0.838, 'f1_score': 0.834},
        'GNN-Only': {'accuracy': 0.789, 'precision': 0.785, 'recall': 0.793, 'f1_score': 0.789},
        'Logistic Regression': {'accuracy': 0.756, 'precision': 0.751, 'recall': 0.762, 'f1_score': 0.756}
    }
    
    viz.plot_model_comparison(comparison_results)
    viz.plot_model_comparison_radar(comparison_results)
    
    # Architecture diagram
    viz.plot_architecture_diagram()
    
    # Complexity comparison
    complexity_data = {
        'HGNN-BERT (Proposed)': {'parameters': 115e6, 'time_per_sample': 0.045},
        'BERT-Only': {'parameters': 110e6, 'time_per_sample': 0.038},
        'BiLSTM': {'parameters': 12e6, 'time_per_sample': 0.012},
        'TextCNN': {'parameters': 8e6, 'time_per_sample': 0.008},
        'GNN-Only': {'parameters': 5e6, 'time_per_sample': 0.015}
    }
    
    viz.plot_complexity_comparison(complexity_data)
    
    print("\nSample visualizations generated!")


if __name__ == "__main__":
    generate_sample_visualizations()
