"""
Baseline Models for Fake News Detection
Implements traditional and deep learning baselines for comparative analysis

Baseline Models:
1. Traditional ML: Logistic Regression, SVM, Random Forest, XGBoost
2. Deep Learning: CNN-Text, LSTM, BiLSTM, BERT-only
3. GNN-only: Graph-based without text
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from transformers import BertModel


# =============================================================================
# Traditional Machine Learning Baselines
# =============================================================================

class TraditionalMLBaseline:
    """
    Traditional Machine Learning baselines using TF-IDF features
    """
    
    def __init__(self, model_type: str = "logistic_regression"):
        self.model_type = model_type
        self.vectorizer = TfidfVectorizer(
            max_features=10000,
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95
        )
        self.model = self._create_model()
    
    def _create_model(self):
        """Create the specified ML model"""
        models = {
            "logistic_regression": LogisticRegression(
                max_iter=1000, 
                class_weight='balanced',
                random_state=42
            ),
            "svm": SVC(
                kernel='rbf', 
                probability=True,
                class_weight='balanced',
                random_state=42
            ),
            "random_forest": RandomForestClassifier(
                n_estimators=100,
                max_depth=20,
                class_weight='balanced',
                random_state=42,
                n_jobs=-1
            ),
            "gradient_boosting": GradientBoostingClassifier(
                n_estimators=100,
                max_depth=5,
                random_state=42
            ),
            "naive_bayes": MultinomialNB(alpha=0.1)
        }
        return models.get(self.model_type, models["logistic_regression"])
    
    def fit(self, texts: List[str], labels: List[int]):
        """Train the model"""
        X = self.vectorizer.fit_transform(texts)
        self.model.fit(X, labels)
        return self
    
    def predict(self, texts: List[str]) -> np.ndarray:
        """Make predictions"""
        X = self.vectorizer.transform(texts)
        return self.model.predict(X)
    
    def predict_proba(self, texts: List[str]) -> np.ndarray:
        """Get prediction probabilities"""
        X = self.vectorizer.transform(texts)
        return self.model.predict_proba(X)
    
    def evaluate(self, texts: List[str], labels: List[int]) -> Dict[str, float]:
        """Evaluate model performance"""
        predictions = self.predict(texts)
        
        return {
            'accuracy': accuracy_score(labels, predictions),
            'precision': precision_score(labels, predictions, average='weighted'),
            'recall': recall_score(labels, predictions, average='weighted'),
            'f1_score': f1_score(labels, predictions, average='weighted')
        }


# =============================================================================
# Deep Learning Baselines
# =============================================================================

class TextCNN(nn.Module):
    """
    Text CNN for fake news detection
    Based on Kim (2014) CNN for sentence classification
    """
    
    def __init__(
        self,
        vocab_size: int = 30000,
        embedding_dim: int = 300,
        num_filters: int = 100,
        filter_sizes: List[int] = [3, 4, 5],
        num_classes: int = 2,
        dropout: float = 0.5
    ):
        super().__init__()
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        # Convolutional layers with different kernel sizes
        self.convs = nn.ModuleList([
            nn.Conv1d(embedding_dim, num_filters, fs) 
            for fs in filter_sizes
        ])
        
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(filter_sizes), num_classes)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Input tensor [batch_size, seq_length]
        
        Returns:
            Logits [batch_size, num_classes]
        """
        # Embedding: [batch, seq_len, embed_dim]
        embedded = self.embedding(x)
        
        # Transpose for conv1d: [batch, embed_dim, seq_len]
        embedded = embedded.permute(0, 2, 1)
        
        # Convolutions with max pooling
        conv_outputs = []
        for conv in self.convs:
            conv_out = F.relu(conv(embedded))
            pooled = F.max_pool1d(conv_out, conv_out.size(2)).squeeze(2)
            conv_outputs.append(pooled)
        
        # Concatenate all filter outputs
        concat = torch.cat(conv_outputs, dim=1)
        
        # Dropout and classification
        dropped = self.dropout(concat)
        logits = self.fc(dropped)
        
        return logits


class LSTMClassifier(nn.Module):
    """
    LSTM-based classifier for fake news detection
    """
    
    def __init__(
        self,
        vocab_size: int = 30000,
        embedding_dim: int = 300,
        hidden_dim: int = 256,
        num_layers: int = 2,
        num_classes: int = 2,
        dropout: float = 0.3,
        bidirectional: bool = True
    ):
        super().__init__()
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )
        
        hidden_size = hidden_dim * 2 if bidirectional else hidden_dim
        
        self.attention = nn.Linear(hidden_size, 1)
        
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )
    
    def forward(
        self, 
        x: torch.Tensor, 
        lengths: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass with attention
        
        Args:
            x: Input tensor [batch_size, seq_length]
            lengths: Sequence lengths for packing
        
        Returns:
            Logits [batch_size, num_classes]
        """
        # Embedding
        embedded = self.embedding(x)  # [batch, seq_len, embed_dim]
        
        # LSTM
        lstm_out, _ = self.lstm(embedded)  # [batch, seq_len, hidden*2]
        
        # Attention
        attn_weights = F.softmax(self.attention(lstm_out), dim=1)
        context = torch.sum(attn_weights * lstm_out, dim=1)
        
        # Classification
        logits = self.classifier(context)
        
        return logits


class BERTOnlyClassifier(nn.Module):
    """
    BERT-only baseline (without graph component)
    """
    
    def __init__(
        self,
        model_name: str = "bert-base-uncased",
        num_classes: int = 2,
        dropout: float = 0.1,
        freeze_layers: int = 0
    ):
        super().__init__()
        
        self.bert = BertModel.from_pretrained(model_name)
        
        # Optionally freeze layers
        if freeze_layers > 0:
            for param in self.bert.embeddings.parameters():
                param.requires_grad = False
            for i in range(freeze_layers):
                for param in self.bert.encoder.layer[i].parameters():
                    param.requires_grad = False
        
        self.classifier = nn.Sequential(
            nn.Linear(768, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            input_ids: Token IDs [batch_size, seq_length]
            attention_mask: Attention mask [batch_size, seq_length]
        
        Returns:
            Logits [batch_size, num_classes]
        """
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True
        )
        
        # Use CLS token
        cls_output = outputs.last_hidden_state[:, 0, :]
        
        logits = self.classifier(cls_output)
        
        return logits


class GNNOnlyClassifier(nn.Module):
    """
    GNN-only baseline (without text component)
    Uses only propagation graph features
    """
    
    def __init__(
        self,
        node_feature_dim: int = 32,
        hidden_dim: int = 256,
        num_layers: int = 3,
        num_classes: int = 2,
        dropout: float = 0.2
    ):
        super().__init__()
        
        from proposed_model import GraphAttentionLayer
        
        self.input_projection = nn.Linear(node_feature_dim, hidden_dim)
        
        # GAT layers
        self.gat_layers = nn.ModuleList()
        for i in range(num_layers):
            self.gat_layers.append(
                GraphAttentionLayer(
                    in_features=hidden_dim if i == 0 else hidden_dim * 4,
                    out_features=hidden_dim,
                    num_heads=4,
                    dropout=dropout,
                    concat=True if i < num_layers - 1 else False
                )
            )
        
        # Graph pooling
        self.pool = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )
    
    def forward(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            node_features: Node features [total_nodes, node_feature_dim]
            edge_index: Edge connectivity [2, total_edges]
            batch: Batch assignment [total_nodes]
        
        Returns:
            Logits [batch_size, num_classes]
        """
        # Input projection
        x = self.input_projection(node_features)
        x = F.relu(x)
        
        # GAT layers
        for gat_layer in self.gat_layers:
            x = gat_layer(x, edge_index)
            x = F.relu(x)
        
        # Graph pooling
        attention_weights = self.pool(x).squeeze(-1)
        
        batch_size = batch.max().item() + 1
        graph_features = []
        
        for i in range(batch_size):
            mask = batch == i
            node_feats = x[mask]
            att_weights = F.softmax(attention_weights[mask], dim=0)
            graph_feat = (node_feats * att_weights.unsqueeze(-1)).sum(dim=0)
            graph_features.append(graph_feat)
        
        graph_features = torch.stack(graph_features, dim=0)
        
        # Classification
        logits = self.classifier(graph_features)
        
        return logits


class SimpleFusionBaseline(nn.Module):
    """
    Simple concatenation-based fusion baseline
    Combines BERT and GNN features without attention fusion
    """
    
    def __init__(
        self,
        bert_model_name: str = "bert-base-uncased",
        node_feature_dim: int = 32,
        gnn_hidden_dim: int = 128,
        num_classes: int = 2,
        dropout: float = 0.3
    ):
        super().__init__()
        
        # BERT encoder
        self.bert = BertModel.from_pretrained(bert_model_name)
        
        # Simple GNN encoder
        self.gnn_input = nn.Linear(node_feature_dim, gnn_hidden_dim)
        self.gnn_layer = nn.Linear(gnn_hidden_dim, gnn_hidden_dim)
        
        # Simple concatenation classifier
        self.classifier = nn.Sequential(
            nn.Linear(768 + gnn_hidden_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor
    ) -> torch.Tensor:
        """Forward pass with simple concatenation"""
        # BERT encoding
        bert_outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True
        )
        text_features = bert_outputs.last_hidden_state[:, 0, :]
        
        # Simple GNN (mean pooling)
        x = F.relu(self.gnn_input(node_features))
        x = F.relu(self.gnn_layer(x))
        
        # Mean pooling per graph
        batch_size = batch.max().item() + 1
        graph_features = []
        for i in range(batch_size):
            mask = batch == i
            graph_features.append(x[mask].mean(dim=0))
        graph_features = torch.stack(graph_features, dim=0)
        
        # Concatenate
        combined = torch.cat([text_features, graph_features], dim=-1)
        
        logits = self.classifier(combined)
        
        return logits


# =============================================================================
# Baseline Model Factory
# =============================================================================

class BaselineFactory:
    """Factory class for creating baseline models"""
    
    @staticmethod
    def create_traditional_ml(model_type: str) -> TraditionalMLBaseline:
        """Create traditional ML baseline"""
        valid_types = [
            "logistic_regression", "svm", "random_forest",
            "gradient_boosting", "naive_bayes"
        ]
        if model_type not in valid_types:
            raise ValueError(f"Invalid model type. Choose from: {valid_types}")
        return TraditionalMLBaseline(model_type)
    
    @staticmethod
    def create_deep_learning(
        model_type: str,
        **kwargs
    ) -> nn.Module:
        """Create deep learning baseline"""
        models = {
            "text_cnn": TextCNN,
            "lstm": LSTMClassifier,
            "bert_only": BERTOnlyClassifier,
            "gnn_only": GNNOnlyClassifier,
            "simple_fusion": SimpleFusionBaseline
        }
        
        if model_type not in models:
            raise ValueError(f"Invalid model type. Choose from: {list(models.keys())}")
        
        return models[model_type](**kwargs)
    
    @staticmethod
    def get_all_baselines() -> Dict[str, str]:
        """Get all available baseline models"""
        return {
            "traditional": [
                "logistic_regression", "svm", "random_forest",
                "gradient_boosting", "naive_bayes"
            ],
            "deep_learning": [
                "text_cnn", "lstm", "bert_only", 
                "gnn_only", "simple_fusion"
            ]
        }


def compare_complexity():
    """
    Compare model complexity (parameters, FLOPs)
    """
    from proposed_model import HGNN_BERT
    
    def count_parameters(model):
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    models = {
        "HGNN-BERT (Proposed)": HGNN_BERT(),
        "BERT-Only": BERTOnlyClassifier(),
        "Text-CNN": TextCNN(),
        "BiLSTM": LSTMClassifier(),
        "GNN-Only": GNNOnlyClassifier(),
        "Simple Fusion": SimpleFusionBaseline()
    }
    
    print("\nModel Complexity Comparison")
    print("=" * 50)
    print(f"{'Model':<25} {'Parameters':>15}")
    print("-" * 50)
    
    for name, model in models.items():
        params = count_parameters(model)
        print(f"{name:<25} {params:>15,}")
    
    print("=" * 50)


if __name__ == "__main__":
    print("Testing Baseline Models...")
    
    # Test traditional ML
    print("\n1. Testing Traditional ML Baselines...")
    texts = ["This is fake news!", "Legitimate news report.", "Shocking claim!"] * 10
    labels = [1, 0, 1] * 10
    
    for model_type in ["logistic_regression", "svm", "random_forest"]:
        model = TraditionalMLBaseline(model_type)
        model.fit(texts, labels)
        metrics = model.evaluate(texts, labels)
        print(f"  {model_type}: Accuracy={metrics['accuracy']:.3f}")
    
    # Test deep learning
    print("\n2. Testing Deep Learning Baselines...")
    
    batch_size = 4
    seq_length = 128
    
    # Text CNN
    x = torch.randint(0, 1000, (batch_size, seq_length))
    cnn = TextCNN()
    out = cnn(x)
    print(f"  TextCNN output shape: {out.shape}")
    
    # LSTM
    lstm = LSTMClassifier()
    out = lstm(x)
    print(f"  LSTM output shape: {out.shape}")
    
    # BERT-only
    input_ids = torch.randint(0, 30000, (batch_size, seq_length))
    attention_mask = torch.ones(batch_size, seq_length)
    bert = BERTOnlyClassifier()
    out = bert(input_ids, attention_mask)
    print(f"  BERT-only output shape: {out.shape}")
    
    print("\n3. Model Complexity Comparison")
    compare_complexity()
    
    print("\nAll baseline tests passed!")
