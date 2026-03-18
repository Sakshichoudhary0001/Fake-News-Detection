"""
Comparative Analysis Module for Fake News Detection
Compares proposed HGNN-BERT with baseline models
"""

import os
import time
import json
from typing import Dict, List, Tuple, Optional
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
from tqdm import tqdm

from config import Config, get_config
from proposed_model import HGNN_BERT, create_model
from baseline_models import (
    TraditionalMLBaseline, TextCNN, LSTMClassifier,
    BERTOnlyClassifier, GNNOnlyClassifier, SimpleFusionBaseline,
    BaselineFactory
)
from data_preprocessing import DataLoader as FakeNewsDataLoader
from visualizations import Visualizer


class ModelEvaluator:
    """Comprehensive model evaluation class"""
    
    def __init__(self, config: Config):
        self.config = config
        self.device = config.device
        self.results = {}
    
    def evaluate_metrics(
        self,
        y_true: List[int],
        y_pred: List[int],
        y_probs: Optional[np.ndarray] = None
    ) -> Dict[str, float]:
        """Calculate all evaluation metrics"""
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
            'recall': recall_score(y_true, y_pred, average='weighted', zero_division=0),
            'f1_score': f1_score(y_true, y_pred, average='weighted', zero_division=0),
            'precision_macro': precision_score(y_true, y_pred, average='macro', zero_division=0),
            'recall_macro': recall_score(y_true, y_pred, average='macro', zero_division=0),
            'f1_macro': f1_score(y_true, y_pred, average='macro', zero_division=0)
        }
        
        # AUC-ROC if probabilities available
        if y_probs is not None and len(np.unique(y_true)) == 2:
            try:
                metrics['auc_roc'] = roc_auc_score(y_true, y_probs[:, 1])
            except:
                metrics['auc_roc'] = 0.0
        
        return metrics
    
    def measure_complexity(
        self,
        model: nn.Module,
        sample_input: Dict[str, torch.Tensor],
        num_runs: int = 100
    ) -> Dict[str, float]:
        """Measure model complexity (parameters and inference time)"""
        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        # Measure inference time
        model.eval()
        
        # Warm up
        for _ in range(10):
            with torch.no_grad():
                _ = model(**sample_input)
        
        # Measure
        start_time = time.time()
        for _ in range(num_runs):
            with torch.no_grad():
                _ = model(**sample_input)
        total_time = time.time() - start_time
        
        return {
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'avg_inference_time': total_time / num_runs,
            'time_per_sample': total_time / (num_runs * sample_input['input_ids'].shape[0])
        }


class ComparativeAnalysis:
    """
    Comprehensive comparative analysis between proposed model and baselines
    """
    
    def __init__(self, config: Config):
        self.config = config
        self.device = config.device
        self.evaluator = ModelEvaluator(config)
        self.visualizer = Visualizer(config.evaluation.visualization_dir)
        
        self.results = {}
        self.complexity = {}
    
    def evaluate_traditional_ml(
        self,
        texts_train: List[str],
        labels_train: List[int],
        texts_test: List[str],
        labels_test: List[int]
    ) -> Dict[str, Dict]:
        """Evaluate traditional ML baselines"""
        print("\n" + "="*50)
        print("Evaluating Traditional ML Baselines")
        print("="*50)
        
        models = ['logistic_regression', 'svm', 'random_forest', 'gradient_boosting', 'naive_bayes']
        results = {}
        
        for model_name in tqdm(models, desc="Traditional ML"):
            try:
                model = TraditionalMLBaseline(model_name)
                
                # Train
                start_time = time.time()
                model.fit(texts_train, labels_train)
                train_time = time.time() - start_time
                
                # Predict
                start_time = time.time()
                predictions = model.predict(texts_test)
                inference_time = time.time() - start_time
                
                probabilities = model.predict_proba(texts_test)
                
                # Evaluate
                metrics = self.evaluator.evaluate_metrics(labels_test, predictions, probabilities)
                metrics['train_time'] = train_time
                metrics['inference_time'] = inference_time
                
                results[model_name.replace('_', ' ').title()] = metrics
                
            except Exception as e:
                print(f"  Error with {model_name}: {e}")
        
        return results
    
    @torch.no_grad()
    def evaluate_deep_learning(
        self,
        test_loader: torch.utils.data.DataLoader,
        models_dict: Dict[str, nn.Module]
    ) -> Dict[str, Dict]:
        """Evaluate deep learning models"""
        print("\n" + "="*50)
        print("Evaluating Deep Learning Models")
        print("="*50)
        
        results = {}
        
        for model_name, model in tqdm(models_dict.items(), desc="Deep Learning"):
            try:
                model = model.to(self.device)
                model.eval()
                
                all_preds = []
                all_labels = []
                all_probs = []
                
                start_time = time.time()
                
                for batch in test_loader:
                    # Move to device
                    input_ids = batch['input_ids'].to(self.device)
                    attention_mask = batch['attention_mask'].to(self.device)
                    labels = batch['labels'].to(self.device)
                    
                    # Different forward pass based on model type
                    if isinstance(model, HGNN_BERT):
                        linguistic_features = batch['linguistic_features'].to(self.device)
                        node_features = batch['node_features'].to(self.device)
                        edge_index = batch['edge_index'].to(self.device)
                        batch_indices = batch['batch'].to(self.device)
                        
                        outputs = model(
                            input_ids, attention_mask, node_features,
                            edge_index, batch_indices, linguistic_features
                        )
                        logits = outputs['logits']
                        probs = outputs['probabilities']
                    
                    elif isinstance(model, SimpleFusionBaseline):
                        node_features = batch['node_features'].to(self.device)
                        edge_index = batch['edge_index'].to(self.device)
                        batch_indices = batch['batch'].to(self.device)
                        
                        logits = model(
                            input_ids, attention_mask, node_features,
                            edge_index, batch_indices
                        )
                        probs = torch.softmax(logits, dim=-1)
                    
                    elif isinstance(model, BERTOnlyClassifier):
                        logits = model(input_ids, attention_mask)
                        probs = torch.softmax(logits, dim=-1)
                    
                    elif isinstance(model, GNNOnlyClassifier):
                        node_features = batch['node_features'].to(self.device)
                        edge_index = batch['edge_index'].to(self.device)
                        batch_indices = batch['batch'].to(self.device)
                        
                        logits = model(node_features, edge_index, batch_indices)
                        probs = torch.softmax(logits, dim=-1)
                    
                    else:
                        # TextCNN, LSTM
                        logits = model(input_ids)
                        probs = torch.softmax(logits, dim=-1)
                    
                    preds = logits.argmax(dim=-1)
                    
                    all_preds.extend(preds.cpu().numpy())
                    all_labels.extend(labels.cpu().numpy())
                    all_probs.extend(probs.cpu().numpy())
                
                inference_time = time.time() - start_time
                
                # Calculate metrics
                metrics = self.evaluator.evaluate_metrics(
                    all_labels, all_preds, np.array(all_probs)
                )
                metrics['inference_time'] = inference_time
                
                # Count parameters
                total_params = sum(p.numel() for p in model.parameters())
                metrics['parameters'] = total_params
                
                results[model_name] = metrics
                
            except Exception as e:
                print(f"  Error with {model_name}: {e}")
                import traceback
                traceback.print_exc()
        
        return results
    
    def run_full_comparison(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        test_loader: torch.utils.data.DataLoader
    ) -> Dict:
        """Run full comparative analysis"""
        print("\n" + "="*60)
        print("RUNNING FULL COMPARATIVE ANALYSIS")
        print("="*60)
        
        # Evaluate traditional ML
        traditional_results = self.evaluate_traditional_ml(
            train_df['text'].tolist(),
            train_df['label'].tolist(),
            test_df['text'].tolist(),
            test_df['label'].tolist()
        )
        
        # Create deep learning models
        dl_models = {
            'HGNN-BERT (Proposed)': create_model(self.config),
            'BERT-Only': BERTOnlyClassifier(),
            'GNN-Only': GNNOnlyClassifier(),
            'Simple Fusion': SimpleFusionBaseline(),
            'TextCNN': TextCNN(),
            'BiLSTM': LSTMClassifier()
        }
        
        # Evaluate deep learning
        dl_results = self.evaluate_deep_learning(test_loader, dl_models)
        
        # Combine results
        all_results = {**traditional_results, **dl_results}
        self.results = all_results
        
        # Generate comparison report
        self._generate_report(all_results)
        
        return all_results
    
    def _generate_report(self, results: Dict):
        """Generate comparison report"""
        print("\n" + "="*80)
        print("COMPARATIVE ANALYSIS RESULTS")
        print("="*80)
        
        # Create comparison table
        metrics_to_show = ['accuracy', 'precision', 'recall', 'f1_score', 'auc_roc']
        
        print(f"\n{'Model':<30} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'AUC-ROC':<12}")
        print("-" * 90)
        
        # Sort by F1 score
        sorted_results = sorted(results.items(), key=lambda x: x[1].get('f1_score', 0), reverse=True)
        
        for model_name, metrics in sorted_results:
            acc = metrics.get('accuracy', 0)
            prec = metrics.get('precision', 0)
            rec = metrics.get('recall', 0)
            f1 = metrics.get('f1_score', 0)
            auc = metrics.get('auc_roc', 0)
            
            print(f"{model_name:<30} {acc:<12.4f} {prec:<12.4f} {rec:<12.4f} {f1:<12.4f} {auc:<12.4f}")
        
        print("-" * 90)
        
        # Highlight best model
        best_model = sorted_results[0][0]
        best_f1 = sorted_results[0][1]['f1_score']
        
        print(f"\nBest Model: {best_model} (F1-Score: {best_f1:.4f})")
        
        # Calculate improvement over baselines
        proposed_f1 = results.get('HGNN-BERT (Proposed)', {}).get('f1_score', 0)
        if proposed_f1 > 0:
            print(f"\nImprovement of HGNN-BERT over baselines:")
            for model_name, metrics in sorted_results[1:]:
                baseline_f1 = metrics.get('f1_score', 0)
                if baseline_f1 > 0:
                    improvement = ((proposed_f1 - baseline_f1) / baseline_f1) * 100
                    print(f"  vs {model_name}: +{improvement:.2f}%")
        
        print("="*80)
        
        # Save results to JSON
        results_path = os.path.join(self.config.evaluation.results_dir, 'comparison_results.json')
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to: {results_path}")
    
    def generate_visualizations(self, test_results: Dict = None):
        """Generate all comparison visualizations"""
        if not self.results:
            print("No results available. Run comparison first.")
            return
        
        print("\nGenerating comparison visualizations...")
        
        # Model comparison bar chart
        self.visualizer.plot_model_comparison(self.results)
        
        # Radar chart
        self.visualizer.plot_model_comparison_radar(self.results)
        
        # Complexity comparison if available
        if self.complexity:
            self.visualizer.plot_complexity_comparison(self.complexity)
        
        print("Visualizations generated!")
    
    def create_latex_table(self) -> str:
        """Generate LaTeX table for paper"""
        if not self.results:
            return ""
        
        latex = "\\begin{table}[h]\n\\centering\n"
        latex += "\\caption{Comparative Analysis of Fake News Detection Models}\n"
        latex += "\\label{tab:comparison}\n"
        latex += "\\begin{tabular}{lcccc}\n"
        latex += "\\hline\n"
        latex += "Model & Accuracy & Precision & Recall & F1-Score \\\\\n"
        latex += "\\hline\n"
        
        sorted_results = sorted(self.results.items(), 
                               key=lambda x: x[1].get('f1_score', 0), 
                               reverse=True)
        
        for model_name, metrics in sorted_results:
            acc = metrics.get('accuracy', 0)
            prec = metrics.get('precision', 0)
            rec = metrics.get('recall', 0)
            f1 = metrics.get('f1_score', 0)
            
            # Bold for best
            if model_name == sorted_results[0][0]:
                latex += f"\\textbf{{{model_name}}} & \\textbf{{{acc:.4f}}} & "
                latex += f"\\textbf{{{prec:.4f}}} & \\textbf{{{rec:.4f}}} & "
                latex += f"\\textbf{{{f1:.4f}}} \\\\\n"
            else:
                latex += f"{model_name} & {acc:.4f} & {prec:.4f} & {rec:.4f} & {f1:.4f} \\\\\n"
        
        latex += "\\hline\n"
        latex += "\\end{tabular}\n"
        latex += "\\end{table}"
        
        return latex


def run_comparative_study():
    """Run complete comparative study"""
    print("="*60)
    print("FAKE NEWS DETECTION - COMPARATIVE STUDY")
    print("="*60)
    
    # Initialize
    config = get_config()
    data_loader = FakeNewsDataLoader(config)
    
    # Load and preprocess data
    print("\n1. Loading and preprocessing data...")
    df = data_loader.load_dataset("sample")
    df = data_loader.preprocess(df)
    
    # Create splits
    train_df, val_df, test_df = data_loader.create_splits(df)
    
    # Create data loaders
    _, _, test_loader = data_loader.create_dataloaders(train_df, val_df, test_df)
    
    # Run comparison
    analysis = ComparativeAnalysis(config)
    results = analysis.run_full_comparison(train_df, test_df, test_loader)
    
    # Generate visualizations
    analysis.generate_visualizations()
    
    # Generate LaTeX table
    latex_table = analysis.create_latex_table()
    print("\nLaTeX Table:")
    print(latex_table)
    
    # Save LaTeX table
    latex_path = os.path.join(config.evaluation.results_dir, 'comparison_table.tex')
    with open(latex_path, 'w') as f:
        f.write(latex_table)
    print(f"\nLaTeX table saved to: {latex_path}")
    
    return results


if __name__ == "__main__":
    results = run_comparative_study()
