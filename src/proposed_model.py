"""
HGNN-BERT: Hybrid Graph Neural Network with BERT for Fake News Detection

A novel algorithm that combines:
1. BERT for semantic text encoding
2. Graph Attention Networks (GAT) for propagation pattern analysis
3. Multi-head attention fusion mechanism
4. Linguistic feature integration

Authors: [Your Name]
Date: 2026
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional
from transformers import BertModel, BertConfig
import math


class TextEncoder(nn.Module):
    """
    BERT-based Text Encoder
    Extracts semantic features from news article text
    """
    
    def __init__(
        self,
        model_name: str = "bert-base-uncased",
        hidden_size: int = 768,
        dropout: float = 0.1,
        freeze_layers: int = 6
    ):
        super().__init__()
        
        # Load pre-trained BERT
        self.bert = BertModel.from_pretrained(model_name)
        self.hidden_size = hidden_size
        
        # Freeze early layers
        if freeze_layers > 0:
            for param in self.bert.embeddings.parameters():
                param.requires_grad = False
            for i in range(freeze_layers):
                for param in self.bert.encoder.layer[i].parameters():
                    param.requires_grad = False
        
        # Additional projection layer
        self.projection = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Dropout(dropout)
        )
    
    def forward(
        self, 
        input_ids: torch.Tensor, 
        attention_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass
        
        Args:
            input_ids: Token IDs [batch_size, seq_length]
            attention_mask: Attention mask [batch_size, seq_length]
        
        Returns:
            cls_output: CLS token representation [batch_size, hidden_size]
            sequence_output: Full sequence representation [batch_size, seq_length, hidden_size]
        """
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True
        )
        
        # Get CLS token and sequence outputs
        cls_output = outputs.last_hidden_state[:, 0, :]
        sequence_output = outputs.last_hidden_state
        
        # Project CLS token
        cls_output = self.projection(cls_output)
        
        return cls_output, sequence_output


class GraphAttentionLayer(nn.Module):
    """
    Graph Attention Layer (GAT)
    Processes propagation graph structure
    """
    
    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_heads: int = 4,
        dropout: float = 0.2,
        concat: bool = True
    ):
        super().__init__()
        
        self.in_features = in_features
        self.out_features = out_features
        self.num_heads = num_heads
        self.concat = concat
        
        # Linear transformations for each head
        self.W = nn.Linear(in_features, out_features * num_heads, bias=False)
        
        # Attention mechanism
        self.a = nn.Parameter(torch.zeros(1, num_heads, 2 * out_features))
        nn.init.xavier_uniform_(self.a)
        
        self.leaky_relu = nn.LeakyReLU(0.2)
        self.dropout = nn.Dropout(dropout)
        
        # Layer normalization
        self.layer_norm = nn.LayerNorm(out_features * num_heads if concat else out_features)
    
    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Node features [num_nodes, in_features]
            edge_index: Edge connectivity [2, num_edges]
        
        Returns:
            Updated node features [num_nodes, out_features * num_heads or out_features]
        """
        num_nodes = x.size(0)
        
        # Linear transformation
        h = self.W(x).view(num_nodes, self.num_heads, self.out_features)
        
        if edge_index.size(1) == 0:
            # No edges, return transformed features
            if self.concat:
                return self.layer_norm(h.view(num_nodes, -1))
            return self.layer_norm(h.mean(dim=1))
        
        # Get source and target nodes
        src, dst = edge_index[0], edge_index[1]
        
        # Compute attention scores
        h_src = h[src]  # [num_edges, num_heads, out_features]
        h_dst = h[dst]
        
        # Concatenate and compute attention
        edge_h = torch.cat([h_src, h_dst], dim=-1)  # [num_edges, num_heads, 2*out_features]
        attention = (edge_h * self.a).sum(dim=-1)  # [num_edges, num_heads]
        attention = self.leaky_relu(attention)
        
        # Softmax normalization per destination node
        attention = self._softmax_per_dst(attention, dst, num_nodes)
        attention = self.dropout(attention)
        
        # Aggregate
        out = torch.zeros(num_nodes, self.num_heads, self.out_features, device=x.device)
        src_expanded = src.unsqueeze(-1).unsqueeze(-1).expand(-1, self.num_heads, self.out_features)
        
        # Weighted sum
        weighted_h = h_dst * attention.unsqueeze(-1)
        out.scatter_add_(0, src_expanded, weighted_h)
        
        # Residual connection
        if self.concat:
            out = out.view(num_nodes, -1)
        else:
            out = out.mean(dim=1)
        
        return self.layer_norm(out + x if x.size(-1) == out.size(-1) else out)
    
    def _softmax_per_dst(
        self,
        attention: torch.Tensor,
        dst: torch.Tensor,
        num_nodes: int
    ) -> torch.Tensor:
        """Compute softmax per destination node"""
        # Max for numerical stability
        max_att = torch.zeros(num_nodes, attention.size(1), device=attention.device)
        max_att.scatter_reduce_(0, dst.unsqueeze(-1).expand(-1, attention.size(1)), 
                                attention.clone(), reduce='amax', include_self=False)
        attention = attention - max_att[dst]
        
        # Exp and sum
        attention = attention.exp()
        sum_att = torch.zeros(num_nodes, attention.size(1), device=attention.device)
        sum_att.scatter_add_(0, dst.unsqueeze(-1).expand(-1, attention.size(1)), attention)
        
        return attention / (sum_att[dst] + 1e-8)


class PropagationEncoder(nn.Module):
    """
    Graph Neural Network Encoder for Propagation Patterns
    Uses multiple GAT layers to learn propagation dynamics
    """
    
    def __init__(
        self,
        node_feature_dim: int = 32,
        hidden_dim: int = 256,
        output_dim: int = 128,
        num_layers: int = 3,
        num_heads: int = 4,
        dropout: float = 0.2
    ):
        super().__init__()
        
        self.input_projection = nn.Linear(node_feature_dim, hidden_dim)
        
        # GAT layers
        self.gat_layers = nn.ModuleList()
        
        for i in range(num_layers):
            in_dim = hidden_dim if i == 0 else hidden_dim * num_heads
            out_dim = hidden_dim if i < num_layers - 1 else output_dim
            concat = i < num_layers - 1
            
            self.gat_layers.append(
                GraphAttentionLayer(
                    in_features=in_dim,
                    out_features=out_dim,
                    num_heads=num_heads if concat else 1,
                    dropout=dropout,
                    concat=concat
                )
            )
        
        self.dropout = nn.Dropout(dropout)
        
        # Graph-level pooling
        self.graph_pool = nn.Sequential(
            nn.Linear(output_dim, output_dim),
            nn.Tanh(),
            nn.Linear(output_dim, 1)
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
            Graph-level representation [batch_size, output_dim]
        """
        # Input projection
        x = self.input_projection(node_features)
        x = F.gelu(x)
        x = self.dropout(x)
        
        # GAT layers
        for gat_layer in self.gat_layers:
            x = gat_layer(x, edge_index)
            x = F.gelu(x)
            x = self.dropout(x)
        
        # Attention-based graph pooling
        attention_weights = self.graph_pool(x).squeeze(-1)
        
        # Softmax per graph in batch
        batch_size = batch.max().item() + 1
        graph_features = []
        
        for i in range(batch_size):
            mask = batch == i
            node_feats = x[mask]
            att_weights = F.softmax(attention_weights[mask], dim=0)
            graph_feat = (node_feats * att_weights.unsqueeze(-1)).sum(dim=0)
            graph_features.append(graph_feat)
        
        return torch.stack(graph_features, dim=0)


class MultiHeadAttentionFusion(nn.Module):
    """
    Multi-Head Attention Fusion Module
    Combines text and graph representations using attention mechanism
    """
    
    def __init__(
        self,
        text_dim: int = 768,
        graph_dim: int = 128,
        fusion_dim: int = 256,
        num_heads: int = 8,
        dropout: float = 0.2
    ):
        super().__init__()
        
        # Project to common dimension
        self.text_projection = nn.Linear(text_dim, fusion_dim)
        self.graph_projection = nn.Linear(graph_dim, fusion_dim)
        
        # Multi-head attention
        self.multihead_attn = nn.MultiheadAttention(
            embed_dim=fusion_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # Fusion layer
        self.fusion = nn.Sequential(
            nn.Linear(fusion_dim * 2, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, fusion_dim)
        )
        
        # Gating mechanism
        self.gate = nn.Sequential(
            nn.Linear(fusion_dim * 2, fusion_dim),
            nn.Sigmoid()
        )
    
    def forward(
        self,
        text_features: torch.Tensor,
        graph_features: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            text_features: Text representation [batch_size, text_dim]
            graph_features: Graph representation [batch_size, graph_dim]
        
        Returns:
            Fused representation [batch_size, fusion_dim]
        """
        # Project
        text_proj = self.text_projection(text_features)
        graph_proj = self.graph_projection(graph_features)
        
        # Prepare for attention (add sequence dimension)
        query = text_proj.unsqueeze(1)  # [batch, 1, fusion_dim]
        key_value = torch.stack([text_proj, graph_proj], dim=1)  # [batch, 2, fusion_dim]
        
        # Cross-attention
        attn_output, _ = self.multihead_attn(query, key_value, key_value)
        attn_output = attn_output.squeeze(1)  # [batch, fusion_dim]
        
        # Concatenate and fuse
        combined = torch.cat([text_proj, graph_proj], dim=-1)
        fused = self.fusion(combined)
        
        # Gating
        gate_weight = self.gate(combined)
        output = gate_weight * attn_output + (1 - gate_weight) * fused
        
        return output


class LinguisticFeatureEncoder(nn.Module):
    """
    Encoder for hand-crafted linguistic features
    """
    
    def __init__(
        self,
        input_dim: int = 8,
        hidden_dim: int = 64,
        output_dim: int = 32,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.ReLU()
        )
    
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.encoder(features)


class HGNN_BERT(nn.Module):
    """
    HGNN-BERT: Hybrid Graph Neural Network with BERT for Fake News Detection
    
    Architecture:
    1. TextEncoder: BERT-based text encoding
    2. PropagationEncoder: GAT-based propagation pattern encoding
    3. LinguisticFeatureEncoder: Hand-crafted feature encoding
    4. MultiHeadAttentionFusion: Attention-based feature fusion
    5. Classifier: Final classification head
    
    Novel contributions:
    - Hybrid approach combining semantic and structural features
    - Attention-based fusion mechanism
    - Propagation-aware graph encoding
    """
    
    def __init__(
        self,
        bert_model_name: str = "bert-base-uncased",
        bert_hidden_size: int = 768,
        bert_dropout: float = 0.1,
        freeze_bert_layers: int = 6,
        node_feature_dim: int = 32,
        gnn_hidden_dim: int = 256,
        gnn_output_dim: int = 128,
        gnn_num_layers: int = 3,
        gnn_heads: int = 4,
        gnn_dropout: float = 0.2,
        fusion_hidden_dim: int = 256,
        fusion_dropout: float = 0.3,
        num_classes: int = 2,
        linguistic_feature_dim: int = 8
    ):
        super().__init__()
        
        self.num_classes = num_classes
        
        # Text Encoder
        self.text_encoder = TextEncoder(
            model_name=bert_model_name,
            hidden_size=bert_hidden_size,
            dropout=bert_dropout,
            freeze_layers=freeze_bert_layers
        )
        
        # Propagation Graph Encoder
        self.propagation_encoder = PropagationEncoder(
            node_feature_dim=node_feature_dim,
            hidden_dim=gnn_hidden_dim,
            output_dim=gnn_output_dim,
            num_layers=gnn_num_layers,
            num_heads=gnn_heads,
            dropout=gnn_dropout
        )
        
        # Linguistic Feature Encoder
        self.linguistic_encoder = LinguisticFeatureEncoder(
            input_dim=linguistic_feature_dim,
            hidden_dim=64,
            output_dim=32,
            dropout=fusion_dropout
        )
        
        # Multi-Head Attention Fusion
        self.fusion = MultiHeadAttentionFusion(
            text_dim=bert_hidden_size,
            graph_dim=gnn_output_dim,
            fusion_dim=fusion_hidden_dim,
            num_heads=8,
            dropout=fusion_dropout
        )
        
        # Classification Head
        self.classifier = nn.Sequential(
            nn.Linear(fusion_hidden_dim + 32, 128),  # +32 for linguistic features
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(fusion_dropout),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(fusion_dropout),
            nn.Linear(64, num_classes)
        )
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize model weights"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor,
        linguistic_features: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass
        
        Args:
            input_ids: Token IDs [batch_size, seq_length]
            attention_mask: Attention mask [batch_size, seq_length]
            node_features: Node features [total_nodes, node_feature_dim]
            edge_index: Edge connectivity [2, total_edges]
            batch: Batch assignment for nodes [total_nodes]
            linguistic_features: Hand-crafted features [batch_size, feature_dim]
        
        Returns:
            Dictionary with logits and intermediate representations
        """
        # Encode text
        text_cls, text_sequence = self.text_encoder(input_ids, attention_mask)
        
        # Encode propagation graph
        graph_features = self.propagation_encoder(node_features, edge_index, batch)
        
        # Encode linguistic features
        ling_features = self.linguistic_encoder(linguistic_features)
        
        # Fuse text and graph features
        fused_features = self.fusion(text_cls, graph_features)
        
        # Combine with linguistic features
        combined = torch.cat([fused_features, ling_features], dim=-1)
        
        # Classify
        logits = self.classifier(combined)
        
        return {
            'logits': logits,
            'text_features': text_cls,
            'graph_features': graph_features,
            'fused_features': fused_features,
            'probabilities': F.softmax(logits, dim=-1)
        }
    
    def predict(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor,
        linguistic_features: torch.Tensor
    ) -> torch.Tensor:
        """Make predictions"""
        self.eval()
        with torch.no_grad():
            outputs = self.forward(
                input_ids, attention_mask, node_features, 
                edge_index, batch, linguistic_features
            )
        return outputs['probabilities'].argmax(dim=-1)
    
    def get_attention_weights(self) -> Dict[str, torch.Tensor]:
        """Get attention weights for interpretability"""
        # This can be extended to return attention from fusion layer
        return {}


class HGNNBERTLoss(nn.Module):
    """
    Custom loss function for HGNN-BERT
    Combines cross-entropy with regularization terms
    """
    
    def __init__(
        self,
        alpha: float = 1.0,
        beta: float = 0.1,
        gamma: float = 0.1
    ):
        super().__init__()
        self.alpha = alpha  # Classification loss weight
        self.beta = beta    # Feature consistency loss weight
        self.gamma = gamma  # Regularization weight
        
        self.ce_loss = nn.CrossEntropyLoss()
    
    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        labels: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Compute loss
        
        Args:
            outputs: Model outputs dictionary
            labels: Ground truth labels
        
        Returns:
            Dictionary with loss components
        """
        # Classification loss
        cls_loss = self.ce_loss(outputs['logits'], labels)
        
        # Feature consistency loss (encourage similar predictions from text and graph)
        text_logits = torch.mm(outputs['text_features'], 
                              outputs['text_features'].t())
        graph_logits = torch.mm(outputs['graph_features'],
                               outputs['graph_features'].t())
        
        text_sim = F.softmax(text_logits / 0.5, dim=-1)
        graph_sim = F.softmax(graph_logits / 0.5, dim=-1)
        
        consistency_loss = F.kl_div(
            text_sim.log(), graph_sim, reduction='batchmean'
        )
        
        # Total loss
        total_loss = self.alpha * cls_loss + self.beta * consistency_loss
        
        return {
            'total_loss': total_loss,
            'classification_loss': cls_loss,
            'consistency_loss': consistency_loss
        }


# Factory function
def create_model(config) -> HGNN_BERT:
    """Create HGNN-BERT model from configuration"""
    return HGNN_BERT(
        bert_model_name=config.model.bert_model_name,
        bert_hidden_size=config.model.bert_hidden_size,
        bert_dropout=config.model.bert_dropout,
        freeze_bert_layers=config.model.freeze_bert_layers,
        node_feature_dim=config.model.user_feature_dim,
        gnn_hidden_dim=config.model.gnn_hidden_dim,
        gnn_output_dim=config.model.gnn_output_dim,
        gnn_num_layers=config.model.gnn_num_layers,
        gnn_heads=config.model.gnn_heads,
        gnn_dropout=config.model.gnn_dropout,
        fusion_hidden_dim=config.model.fusion_hidden_dim,
        fusion_dropout=config.model.fusion_dropout,
        num_classes=config.model.num_classes
    )


if __name__ == "__main__":
    # Test model
    print("Testing HGNN-BERT model...")
    
    # Create dummy inputs
    batch_size = 4
    seq_length = 128
    num_nodes = 40  # 10 nodes per sample
    num_edges = 30
    
    input_ids = torch.randint(0, 30000, (batch_size, seq_length))
    attention_mask = torch.ones(batch_size, seq_length)
    node_features = torch.randn(num_nodes, 32)
    edge_index = torch.randint(0, num_nodes, (2, num_edges))
    batch = torch.tensor([0]*10 + [1]*10 + [2]*10 + [3]*10)
    linguistic_features = torch.randn(batch_size, 8)
    
    # Create model
    model = HGNN_BERT()
    
    # Forward pass
    outputs = model(
        input_ids, attention_mask, node_features,
        edge_index, batch, linguistic_features
    )
    
    print(f"Logits shape: {outputs['logits'].shape}")
    print(f"Probabilities: {outputs['probabilities']}")
    print("Model test passed!")
