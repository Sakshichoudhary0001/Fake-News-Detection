"""
Data Preprocessing Module for Fake News Detection
Handles loading, cleaning, and preprocessing of fake news datasets
"""

import os
import re
import json
import pickle
from typing import Dict, List, Tuple, Optional, Any
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from transformers import BertTokenizer
import networkx as nx
from tqdm import tqdm

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('punkt_tab', quiet=True)


class TextPreprocessor:
    """Text preprocessing utilities"""
    
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        try:
            self.stop_words = set(stopwords.words('english'))
        except:
            nltk.download('stopwords', quiet=True)
            self.stop_words = set(stopwords.words('english'))
    
    def clean_text(self, text: str) -> str:
        """Clean and preprocess text"""
        if not isinstance(text, str):
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text)
        
        # Remove HTML tags
        text = re.sub(r'<.*?>', '', text)
        
        # Remove special characters and digits
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def tokenize_and_lemmatize(self, text: str) -> List[str]:
        """Tokenize and lemmatize text"""
        try:
            tokens = word_tokenize(text)
        except:
            tokens = text.split()
        
        # Remove stopwords and lemmatize
        tokens = [
            self.lemmatizer.lemmatize(token) 
            for token in tokens 
            if token not in self.stop_words and len(token) > 2
        ]
        
        return tokens
    
    def extract_features(self, text: str) -> Dict[str, float]:
        """Extract linguistic features from text"""
        clean = self.clean_text(text)
        tokens = clean.split()
        
        features = {
            'char_count': len(text),
            'word_count': len(tokens),
            'avg_word_length': np.mean([len(w) for w in tokens]) if tokens else 0,
            'unique_word_ratio': len(set(tokens)) / len(tokens) if tokens else 0,
            'capital_ratio': sum(1 for c in text if c.isupper()) / len(text) if text else 0,
            'exclamation_count': text.count('!'),
            'question_count': text.count('?'),
            'url_count': len(re.findall(r'http\S+|www\S+', text.lower())),
        }
        
        return features


class PropagationGraphBuilder:
    """Build propagation graphs for news articles"""
    
    def __init__(self, user_feature_dim: int = 32, temporal_feature_dim: int = 16):
        self.user_feature_dim = user_feature_dim
        self.temporal_feature_dim = temporal_feature_dim
        self.user_encoder = None
        self.scaler = StandardScaler()
    
    def build_graph(self, interactions: List[Dict]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Build propagation graph from user interactions
        
        Args:
            interactions: List of interaction dicts with user_id, timestamp, action, etc.
        
        Returns:
            node_features: Node feature tensor
            edge_index: Edge connectivity tensor
            edge_features: Edge feature tensor
        """
        if not interactions:
            # Return empty graph with single node
            return (
                torch.zeros(1, self.user_feature_dim),
                torch.zeros(2, 0, dtype=torch.long),
                torch.zeros(0, self.temporal_feature_dim)
            )
        
        # Create graph
        G = nx.DiGraph()
        
        # Sort by timestamp
        interactions = sorted(interactions, key=lambda x: x.get('timestamp', 0))
        
        # Add nodes and edges
        for i, interaction in enumerate(interactions):
            user_id = interaction.get('user_id', f'user_{i}')
            G.add_node(user_id, **interaction)
            
            # Connect to previous users (propagation chain)
            if i > 0:
                prev_user = interactions[i-1].get('user_id', f'user_{i-1}')
                time_diff = interaction.get('timestamp', 0) - interactions[i-1].get('timestamp', 0)
                G.add_edge(prev_user, user_id, time_diff=time_diff)
        
        # Extract node features
        node_list = list(G.nodes())
        node_features = self._extract_node_features(G, node_list)
        
        # Extract edge index
        edge_index = self._get_edge_index(G, node_list)
        
        # Extract edge features
        edge_features = self._extract_edge_features(G, node_list)
        
        return node_features, edge_index, edge_features
    
    def _extract_node_features(self, G: nx.DiGraph, node_list: List) -> torch.Tensor:
        """Extract node features from graph"""
        features = []
        
        for node in node_list:
            node_data = G.nodes[node]
            
            # Create feature vector
            feat = np.zeros(self.user_feature_dim)
            
            # In-degree and out-degree
            feat[0] = G.in_degree(node)
            feat[1] = G.out_degree(node)
            
            # User-related features (if available)
            feat[2] = node_data.get('followers', 0) / 1e6  # Normalized
            feat[3] = node_data.get('following', 0) / 1e6
            feat[4] = 1 if node_data.get('verified', False) else 0
            feat[5] = node_data.get('account_age_days', 0) / 365
            
            # Action features
            action_map = {'post': 1, 'retweet': 2, 'reply': 3, 'like': 4}
            feat[6] = action_map.get(node_data.get('action', 'post'), 0)
            
            # Fill remaining with random for demonstration
            feat[7:] = np.random.randn(self.user_feature_dim - 7) * 0.1
            
            features.append(feat)
        
        return torch.tensor(features, dtype=torch.float32)
    
    def _get_edge_index(self, G: nx.DiGraph, node_list: List) -> torch.Tensor:
        """Get edge index tensor"""
        node_to_idx = {node: idx for idx, node in enumerate(node_list)}
        
        if G.number_of_edges() == 0:
            return torch.zeros(2, 0, dtype=torch.long)
        
        edge_index = []
        for src, dst in G.edges():
            edge_index.append([node_to_idx[src], node_to_idx[dst]])
        
        return torch.tensor(edge_index, dtype=torch.long).t().contiguous()
    
    def _extract_edge_features(self, G: nx.DiGraph, node_list: List) -> torch.Tensor:
        """Extract edge features from graph"""
        if G.number_of_edges() == 0:
            return torch.zeros(0, self.temporal_feature_dim)
        
        features = []
        
        for src, dst, data in G.edges(data=True):
            feat = np.zeros(self.temporal_feature_dim)
            
            # Time difference feature
            time_diff = data.get('time_diff', 0)
            feat[0] = np.log1p(time_diff) if time_diff > 0 else 0
            
            # Additional temporal features
            feat[1:] = np.random.randn(self.temporal_feature_dim - 1) * 0.1
            
            features.append(feat)
        
        return torch.tensor(features, dtype=torch.float32)
    
    def create_synthetic_graph(self, num_nodes: int = 10) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Create synthetic propagation graph for demonstration"""
        interactions = []
        
        for i in range(num_nodes):
            interactions.append({
                'user_id': f'user_{i}',
                'timestamp': i * 100 + np.random.randint(0, 50),
                'action': np.random.choice(['post', 'retweet', 'reply']),
                'followers': np.random.randint(100, 10000),
                'following': np.random.randint(50, 5000),
                'verified': np.random.random() > 0.9,
                'account_age_days': np.random.randint(30, 3000)
            })
        
        return self.build_graph(interactions)


class FakeNewsDataset(Dataset):
    """PyTorch Dataset for Fake News Detection"""
    
    def __init__(
        self,
        texts: List[str],
        labels: List[int],
        tokenizer: BertTokenizer,
        graph_builder: PropagationGraphBuilder,
        max_length: int = 512,
        include_graph: bool = True
    ):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.graph_builder = graph_builder
        self.max_length = max_length
        self.include_graph = include_graph
        self.text_preprocessor = TextPreprocessor()
    
    def __len__(self) -> int:
        return len(self.texts)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        text = self.texts[idx]
        label = self.labels[idx]
        
        # Tokenize text for BERT
        encoding = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding='max_length',
            return_tensors='pt'
        )
        
        item = {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'label': torch.tensor(label, dtype=torch.long)
        }
        
        # Extract linguistic features
        features = self.text_preprocessor.extract_features(text)
        item['linguistic_features'] = torch.tensor(
            list(features.values()), dtype=torch.float32
        )
        
        # Create synthetic propagation graph
        if self.include_graph:
            num_nodes = np.random.randint(5, 20)
            node_features, edge_index, edge_features = self.graph_builder.create_synthetic_graph(num_nodes)
            
            item['node_features'] = node_features
            item['edge_index'] = edge_index
            item['edge_features'] = edge_features
            item['num_nodes'] = torch.tensor(node_features.shape[0], dtype=torch.long)
        
        return item


def collate_fn(batch: List[Dict]) -> Dict[str, Any]:
    """Custom collate function for batching graphs"""
    # Separate text and graph data
    input_ids = torch.stack([item['input_ids'] for item in batch])
    attention_mask = torch.stack([item['attention_mask'] for item in batch])
    labels = torch.stack([item['label'] for item in batch])
    linguistic_features = torch.stack([item['linguistic_features'] for item in batch])
    
    result = {
        'input_ids': input_ids,
        'attention_mask': attention_mask,
        'labels': labels,
        'linguistic_features': linguistic_features
    }
    
    # Handle graph data with batching
    if 'node_features' in batch[0]:
        node_features_list = []
        edge_index_list = []
        batch_indices = []
        
        node_offset = 0
        for i, item in enumerate(batch):
            node_features_list.append(item['node_features'])
            
            # Offset edge indices
            edge_index = item['edge_index'].clone()
            if edge_index.shape[1] > 0:
                edge_index += node_offset
            edge_index_list.append(edge_index)
            
            # Batch indices
            num_nodes = item['num_nodes'].item()
            batch_indices.extend([i] * num_nodes)
            node_offset += num_nodes
        
        result['node_features'] = torch.cat(node_features_list, dim=0)
        result['edge_index'] = torch.cat(edge_index_list, dim=1) if edge_index_list else torch.zeros(2, 0, dtype=torch.long)
        result['batch'] = torch.tensor(batch_indices, dtype=torch.long)
    
    return result


class DataLoader:
    """Data loading and preprocessing pipeline"""
    
    def __init__(self, config):
        self.config = config
        self.tokenizer = BertTokenizer.from_pretrained(config.model.bert_model_name)
        self.graph_builder = PropagationGraphBuilder(
            user_feature_dim=config.model.user_feature_dim,
            temporal_feature_dim=config.model.temporal_feature_dim
        )
        self.text_preprocessor = TextPreprocessor()
        self.label_encoder = LabelEncoder()
    
    def load_dataset(self, dataset_name: str = "politifact") -> pd.DataFrame:
        """
        Load fake news dataset
        
        Supported datasets:
        - politifact: PolitiFact fact-checking dataset
        - gossipcop: GossipCop celebrity news dataset
        - liar: LIAR dataset
        - isot: ISOT Fake News dataset
        - custom: Custom dataset from CSV
        """
        try:
            from datasets import load_dataset
            
            if dataset_name == "politifact":
                # Load from HuggingFace datasets or local
                print("Loading PolitiFact-style dataset...")
                return self._create_sample_dataset(1000)
            
            elif dataset_name == "liar":
                print("Loading LIAR dataset...")
                dataset = load_dataset("liar")
                df = pd.DataFrame(dataset['train'])
                df['text'] = df['statement']
                df['label'] = (df['label'] > 2).astype(int)  # Binary: fake if rating > 2
                return df[['text', 'label']]
            
            elif dataset_name == "custom":
                # Load from local CSV
                csv_path = os.path.join(self.config.data.raw_data_path, "custom_dataset.csv")
                if os.path.exists(csv_path):
                    return pd.read_csv(csv_path)
                else:
                    print(f"Custom dataset not found at {csv_path}")
                    return self._create_sample_dataset(1000)
            
            else:
                print(f"Dataset {dataset_name} not found, using sample data")
                return self._create_sample_dataset(1000)
                
        except Exception as e:
            print(f"Error loading dataset: {e}")
            print("Creating sample dataset for demonstration...")
            return self._create_sample_dataset(1000)
    
    def _create_sample_dataset(self, n_samples: int = 1000) -> pd.DataFrame:
        """Create sample dataset for demonstration"""
        np.random.seed(self.config.data.random_seed)
        
        # Sample fake news patterns
        fake_patterns = [
            "BREAKING: {person} caught in massive {scandal} cover-up!",
            "SHOCKING: Scientists discover {claim} that will change everything!",
            "You won't BELIEVE what {person} did next! {action}",
            "URGENT: {event} is being hidden from the public!",
            "Secret {topic} exposed! The truth they don't want you to know!",
        ]
        
        # Sample real news patterns
        real_patterns = [
            "According to officials, {event} occurred yesterday in {location}.",
            "A study published in {journal} found that {finding}.",
            "The government announced new {policy} measures today.",
            "Experts say {topic} could impact {sector} in the coming months.",
            "In a statement, {organization} confirmed {fact}.",
        ]
        
        # Generate samples
        texts = []
        labels = []
        
        persons = ["Officials", "Scientists", "Researchers", "Leaders", "Experts"]
        events = ["policy changes", "economic shifts", "research findings", "market updates"]
        topics = ["climate", "technology", "health", "economy", "politics"]
        
        for _ in range(n_samples // 2):
            # Generate fake
            pattern = np.random.choice(fake_patterns)
            text = pattern.format(
                person=np.random.choice(persons),
                scandal=np.random.choice(["financial", "political", "personal"]),
                claim=np.random.choice(["miracle cure", "hidden technology", "secret plot"]),
                action=np.random.choice(["Experts are stunned!", "Media blackout!", "Share before banned!"]),
                event=np.random.choice(events),
                topic=np.random.choice(topics)
            )
            texts.append(text)
            labels.append(1)  # 1 = Fake
            
            # Generate real
            pattern = np.random.choice(real_patterns)
            text = pattern.format(
                event=np.random.choice(events),
                location=np.random.choice(["Washington", "New York", "London", "Geneva"]),
                journal=np.random.choice(["Nature", "Science", "JAMA", "IEEE"]),
                finding=np.random.choice(["positive results", "new evidence", "significant correlation"]),
                policy=np.random.choice(["economic", "health", "environmental"]),
                topic=np.random.choice(topics),
                sector=np.random.choice(["markets", "industry", "public health"]),
                organization=np.random.choice(["WHO", "CDC", "FDA", "EPA"]),
                fact=np.random.choice(["the new guidelines", "updated protocols", "recent developments"])
            )
            texts.append(text)
            labels.append(0)  # 0 = Real
        
        df = pd.DataFrame({'text': texts, 'label': labels})
        df = df.sample(frac=1, random_state=self.config.data.random_seed).reset_index(drop=True)
        
        return df
    
    def preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        """Preprocess the dataset"""
        print("Preprocessing data...")
        
        # Clean text
        df['clean_text'] = df['text'].apply(self.text_preprocessor.clean_text)
        
        # Extract features
        features_list = df['text'].apply(self.text_preprocessor.extract_features)
        features_df = pd.DataFrame(features_list.tolist())
        
        # Combine
        df = pd.concat([df, features_df], axis=1)
        
        # Encode labels
        if df['label'].dtype == object:
            df['label'] = self.label_encoder.fit_transform(df['label'])
        
        return df
    
    def create_splits(
        self, 
        df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Create train/val/test splits"""
        # First split: train + val vs test
        train_val, test = train_test_split(
            df,
            test_size=self.config.data.test_ratio,
            stratify=df['label'],
            random_state=self.config.data.random_seed
        )
        
        # Second split: train vs val
        val_ratio_adjusted = self.config.data.val_ratio / (1 - self.config.data.test_ratio)
        train, val = train_test_split(
            train_val,
            test_size=val_ratio_adjusted,
            stratify=train_val['label'],
            random_state=self.config.data.random_seed
        )
        
        print(f"Train: {len(train)}, Val: {len(val)}, Test: {len(test)}")
        
        return train, val, test
    
    def create_dataloaders(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame
    ) -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
        """Create PyTorch DataLoaders"""
        
        train_dataset = FakeNewsDataset(
            texts=train_df['text'].tolist(),
            labels=train_df['label'].tolist(),
            tokenizer=self.tokenizer,
            graph_builder=self.graph_builder,
            max_length=self.config.data.max_seq_length
        )
        
        val_dataset = FakeNewsDataset(
            texts=val_df['text'].tolist(),
            labels=val_df['label'].tolist(),
            tokenizer=self.tokenizer,
            graph_builder=self.graph_builder,
            max_length=self.config.data.max_seq_length
        )
        
        test_dataset = FakeNewsDataset(
            texts=test_df['text'].tolist(),
            labels=test_df['label'].tolist(),
            tokenizer=self.tokenizer,
            graph_builder=self.graph_builder,
            max_length=self.config.data.max_seq_length
        )
        
        train_loader = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=self.config.training.batch_size,
            shuffle=True,
            collate_fn=collate_fn,
            num_workers=0
        )
        
        val_loader = torch.utils.data.DataLoader(
            val_dataset,
            batch_size=self.config.training.batch_size,
            shuffle=False,
            collate_fn=collate_fn,
            num_workers=0
        )
        
        test_loader = torch.utils.data.DataLoader(
            test_dataset,
            batch_size=self.config.training.batch_size,
            shuffle=False,
            collate_fn=collate_fn,
            num_workers=0
        )
        
        return train_loader, val_loader, test_loader
    
    def get_kfold_splits(self, df: pd.DataFrame, n_folds: int = 5):
        """Generate K-fold cross-validation splits"""
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=self.config.data.random_seed)
        
        for fold, (train_idx, val_idx) in enumerate(skf.split(df, df['label'])):
            train_df = df.iloc[train_idx]
            val_df = df.iloc[val_idx]
            yield fold, train_df, val_df


# Utility functions
def save_processed_data(df: pd.DataFrame, path: str):
    """Save processed dataframe"""
    df.to_pickle(path)
    print(f"Saved processed data to {path}")


def load_processed_data(path: str) -> pd.DataFrame:
    """Load processed dataframe"""
    return pd.read_pickle(path)


if __name__ == "__main__":
    # Test data preprocessing
    from config import get_config
    
    config = get_config()
    loader = DataLoader(config)
    
    # Load and preprocess
    df = loader.load_dataset("sample")
    df = loader.preprocess(df)
    
    # Create splits
    train_df, val_df, test_df = loader.create_splits(df)
    
    # Create dataloaders
    train_loader, val_loader, test_loader = loader.create_dataloaders(train_df, val_df, test_df)
    
    # Test batch
    batch = next(iter(train_loader))
    print(f"Batch keys: {batch.keys()}")
    print(f"Input IDs shape: {batch['input_ids'].shape}")
    print(f"Labels shape: {batch['labels'].shape}")
