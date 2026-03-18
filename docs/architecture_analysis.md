# HGNN-BERT: Comprehensive System Architecture Analysis

## Executive Summary

HGNN-BERT (Hybrid Graph Neural Network with BERT) is a novel fake news detection system that combines semantic text understanding with social propagation pattern analysis. This document provides detailed architecture diagrams, sequence diagrams, and database schema for the complete system.

---

## 1. System Architecture Overview

### 1.1 High-Level Architecture Diagram

```mermaid
flowchart TB
    subgraph Input["📥 Input Layer"]
        RAW[("Raw News Data")]
        TEXT["News Text"]
        META["Metadata"]
        PROP["Propagation Data"]
    end

    subgraph DataPrep["🔧 Data Preprocessing Module"]
        direction TB
        TC["Text Cleaner"]
        TP["Text Preprocessor<br/>- Lowercase<br/>- URL Removal<br/>- HTML Stripping<br/>- Lemmatization"]
        FE["Feature Extractor<br/>- Word Count<br/>- Avg Word Length<br/>- Unique Word Ratio<br/>- Capital Ratio"]
        GB["Graph Builder"]
    end

    subgraph Encoders["🧠 Feature Encoding Layer"]
        direction TB
        subgraph TextEnc["Text Encoder (BERT)"]
            BERT["BERT-base-uncased<br/>(768 dim)"]
            PROJ1["Projection Layer<br/>+ LayerNorm + GELU"]
        end
        
        subgraph GraphEnc["Propagation Encoder (GAT)"]
            GAT1["GAT Layer 1"]
            GAT2["GAT Layer 2"]
            GAT3["GAT Layer 3"]
            POOL["Attention Pooling"]
        end
        
        subgraph LingEnc["Linguistic Encoder"]
            LF["Linguistic Features<br/>(8 dims)"]
            LE["Dense Encoder<br/>→ 32 dims"]
        end
    end

    subgraph Fusion["🔀 Multi-Head Attention Fusion"]
        MHA["Multi-Head Attention<br/>(8 heads)"]
        GATE["Gating Mechanism"]
        CONCAT["Feature Concatenation"]
    end

    subgraph Classifier["🎯 Classification Head"]
        CL1["Dense 288 → 128<br/>+ LayerNorm + GELU"]
        CL2["Dense 128 → 64<br/>+ LayerNorm + GELU"]
        CL3["Dense 64 → 2"]
        OUT["Softmax Output<br/>[Fake, Real]"]
    end

    RAW --> TC --> TP --> TEXT
    RAW --> FE --> META
    RAW --> GB --> PROP
    
    TEXT --> BERT --> PROJ1
    PROP --> GAT1 --> GAT2 --> GAT3 --> POOL
    META --> LF --> LE
    
    PROJ1 --> MHA
    POOL --> MHA
    MHA --> GATE --> CONCAT
    LE --> CONCAT
    
    CONCAT --> CL1 --> CL2 --> CL3 --> OUT
```

### 1.2 Component Architecture

```mermaid
flowchart LR
    subgraph Core["Core Components"]
        direction TB
        CONFIG["config.py<br/>Configuration Management"]
        MAIN["main.py<br/>Entry Point & Orchestration"]
        UTILS["utils.py<br/>Utility Functions"]
    end

    subgraph Data["Data Layer"]
        direction TB
        PREPROC["data_preprocessing.py<br/>• TextPreprocessor<br/>• PropagationGraphBuilder<br/>• FakeNewsDataset<br/>• DataLoader"]
    end

    subgraph Models["Model Layer"]
        direction TB
        PROPOSED["proposed_model.py<br/>• HGNN_BERT<br/>• TextEncoder<br/>• PropagationEncoder<br/>• MultiHeadAttentionFusion"]
        BASELINE["baseline_models.py<br/>• TraditionalMLBaseline<br/>• TextCNN<br/>• LSTMClassifier<br/>• BERTOnlyClassifier"]
    end

    subgraph Training["Training Layer"]
        direction TB
        TRAIN["train.py<br/>• Trainer<br/>• KFoldTrainer<br/>• EarlyStopping"]
    end

    subgraph Evaluation["Evaluation Layer"]
        direction TB
        COMPARE["comparative_analysis.py<br/>• ModelEvaluator<br/>• ComparativeAnalysis"]
        VIS["visualizations.py<br/>• Visualizer<br/>• ROC/PR Curves<br/>• Confusion Matrix"]
    end

    CONFIG --> MAIN
    MAIN --> PREPROC
    PREPROC --> PROPOSED
    PREPROC --> BASELINE
    PROPOSED --> TRAIN
    BASELINE --> TRAIN
    TRAIN --> COMPARE
    COMPARE --> VIS
    UTILS --> MAIN
```

---

## 2. Detailed Sequence Diagrams

### 2.1 Complete Training Workflow

```mermaid
sequenceDiagram
    autonumber
    participant U as User/CLI
    participant M as main.py
    participant C as Config
    participant DL as DataLoader
    participant TP as TextPreprocessor
    participant GB as GraphBuilder
    participant MODEL as HGNN_BERT
    participant TE as TextEncoder
    participant PE as PropagationEncoder
    participant FU as FusionModule
    participant CL as Classifier
    participant TR as Trainer
    participant VIS as Visualizer

    rect rgb(240, 248, 255)
        Note over U,M: 1. Initialization Phase
        U->>M: python main.py --mode all
        M->>C: get_config()
        C-->>M: Config object
        M->>M: set_seed(42)
    end

    rect rgb(255, 245, 238)
        Note over M,GB: 2. Data Preprocessing Phase
        M->>DL: FakeNewsDataLoader(config)
        DL->>DL: load_dataset("sample")
        DL->>TP: TextPreprocessor()
        TP->>TP: clean_text()
        TP->>TP: tokenize_and_lemmatize()
        TP->>TP: extract_features()
        TP-->>DL: Preprocessed text + features
        DL->>GB: PropagationGraphBuilder()
        GB->>GB: build_graph(interactions)
        GB-->>DL: node_features, edge_index
        DL->>DL: create_splits(df)
        DL->>DL: create_dataloaders()
        DL-->>M: train_loader, val_loader, test_loader
    end

    rect rgb(240, 255, 240)
        Note over M,CL: 3. Model Creation Phase
        M->>MODEL: create_model(config)
        MODEL->>TE: TextEncoder(bert-base-uncased)
        TE->>TE: Load pretrained BERT
        TE->>TE: Freeze first 6 layers
        MODEL->>PE: PropagationEncoder()
        PE->>PE: Initialize GAT layers (3)
        MODEL->>FU: MultiHeadAttentionFusion()
        FU->>FU: Setup 8-head attention
        MODEL->>CL: ClassificationHead()
        MODEL-->>M: HGNN_BERT model
    end

    rect rgb(255, 250, 205)
        Note over M,TR: 4. Training Phase
        M->>TR: Trainer(model, config, loaders)
        TR->>TR: Create AdamW optimizer
        TR->>TR: Create OneCycleLR scheduler
        
        loop Each Epoch (1 to 50)
            TR->>TR: train_epoch()
            loop Each Batch
                TR->>MODEL: model(batch)
                MODEL->>TE: encode_text(input_ids, mask)
                TE-->>MODEL: text_features [B, 768]
                MODEL->>PE: encode_graph(nodes, edges)
                PE-->>MODEL: graph_features [B, 128]
                MODEL->>FU: fuse(text, graph)
                FU-->>MODEL: fused_features [B, 256]
                MODEL->>CL: classify(fused + ling)
                CL-->>MODEL: logits [B, 2]
                TR->>TR: compute_loss()
                TR->>TR: backward() + step()
            end
            TR->>TR: validate()
            TR->>TR: check_early_stopping()
        end
        TR-->>M: training_history
    end

    rect rgb(230, 230, 250)
        Note over M,VIS: 5. Evaluation Phase
        M->>TR: trainer.test()
        TR-->>M: test_results
        M->>VIS: plot_training_history()
        M->>VIS: plot_confusion_matrix()
        M->>VIS: plot_roc_curve()
        VIS-->>M: Saved visualizations
    end

    M-->>U: Complete results
```

### 2.2 Inference Pipeline Sequence

```mermaid
sequenceDiagram
    autonumber
    participant API as API/User
    participant PRE as Preprocessor
    participant TOK as BERTTokenizer
    participant GB as GraphBuilder
    participant MODEL as HGNN_BERT
    participant TE as TextEncoder(BERT)
    participant PE as PropagationEncoder(GAT)
    participant FUS as Fusion Module
    participant CLS as Classifier

    API->>PRE: news_article, propagation_data
    
    rect rgb(255, 245, 238)
        Note over PRE,GB: Preprocessing
        PRE->>PRE: clean_text()
        PRE->>PRE: extract_linguistic_features()
        PRE->>TOK: tokenize(text, max_len=512)
        TOK-->>PRE: input_ids, attention_mask
        PRE->>GB: build_graph(propagation_data)
        GB-->>PRE: node_features, edge_index
    end

    rect rgb(240, 255, 240)
        Note over MODEL,CLS: Forward Pass
        PRE->>MODEL: forward(input_ids, mask, graph, ling_features)
        
        par Parallel Encoding
            MODEL->>TE: encode(input_ids, attention_mask)
            TE-->>MODEL: text_features [1, 768]
        and
            MODEL->>PE: encode(node_features, edge_index)
            PE-->>MODEL: graph_features [1, 128]
        end
        
        MODEL->>FUS: fuse(text_features, graph_features)
        FUS->>FUS: multi_head_attention()
        FUS->>FUS: gating_mechanism()
        FUS-->>MODEL: fused_features [1, 256]
        
        MODEL->>MODEL: concat(fused, linguistic) → [1, 288]
        MODEL->>CLS: classify(combined_features)
        CLS-->>MODEL: logits [1, 2]
        MODEL->>MODEL: softmax(logits)
    end

    MODEL-->>API: {"prediction": "Fake/Real", "confidence": 0.95}
```

---

## 3. Database Schema Tables

### 3.1 Core Data Tables

#### Table: `news_articles`
| Column | Type | Constraints | Description |
|--------|------|-------------|-------------|
| `article_id` | VARCHAR(64) | PRIMARY KEY | Unique article identifier |
| `title` | TEXT | NOT NULL | Article headline |
| `content` | TEXT | NOT NULL | Full article text |
| `cleaned_content` | TEXT | | Preprocessed text |
| `source` | VARCHAR(255) | | Publishing source |
| `author` | VARCHAR(255) | | Article author |
| `publish_date` | DATETIME | | Publication timestamp |
| `url` | TEXT | | Original article URL |
| `label` | TINYINT | NOT NULL | 0=Real, 1=Fake |
| `created_at` | DATETIME | DEFAULT NOW() | Record creation time |
| `updated_at` | DATETIME | ON UPDATE NOW() | Last update time |

#### Table: `linguistic_features`
| Column | Type | Constraints | Description |
|--------|------|-------------|-------------|
| `feature_id` | BIGINT | PRIMARY KEY AUTO_INCREMENT | Feature record ID |
| `article_id` | VARCHAR(64) | FOREIGN KEY → news_articles | Associated article |
| `char_count` | INT | | Total character count |
| `word_count` | INT | | Total word count |
| `avg_word_length` | FLOAT | | Average word length |
| `unique_word_ratio` | FLOAT | | Unique words / total words |
| `capital_ratio` | FLOAT | | Capitals / total chars |
| `exclamation_count` | INT | | Number of '!' characters |
| `question_count` | INT | | Number of '?' characters |
| `url_count` | INT | | Embedded URLs count |

#### Table: `users`
| Column | Type | Constraints | Description |
|--------|------|-------------|-------------|
| `user_id` | VARCHAR(64) | PRIMARY KEY | Unique user identifier |
| `username` | VARCHAR(255) | | Display name |
| `followers_count` | INT | DEFAULT 0 | Number of followers |
| `following_count` | INT | DEFAULT 0 | Number following |
| `account_age_days` | INT | | Account age in days |
| `verified` | BOOLEAN | DEFAULT FALSE | Verified account flag |
| `credibility_score` | FLOAT | | Computed credibility (0-1) |
| `created_at` | DATETIME | DEFAULT NOW() | Record creation time |

#### Table: `propagation_interactions`
| Column | Type | Constraints | Description |
|--------|------|-------------|-------------|
| `interaction_id` | BIGINT | PRIMARY KEY AUTO_INCREMENT | Interaction record ID |
| `article_id` | VARCHAR(64) | FOREIGN KEY → news_articles | Associated article |
| `user_id` | VARCHAR(64) | FOREIGN KEY → users | User who interacted |
| `action_type` | ENUM('share', 'retweet', 'comment', 'like') | NOT NULL | Interaction type |
| `timestamp` | DATETIME | NOT NULL | When interaction occurred |
| `parent_interaction_id` | BIGINT | FOREIGN KEY → self | For reply chains |
| `sentiment_score` | FLOAT | | Sentiment of interaction |

### 3.2 Graph Structure Tables

#### Table: `propagation_graphs`
| Column | Type | Constraints | Description |
|--------|------|-------------|-------------|
| `graph_id` | BIGINT | PRIMARY KEY AUTO_INCREMENT | Graph record ID |
| `article_id` | VARCHAR(64) | FOREIGN KEY → news_articles | Associated article |
| `num_nodes` | INT | | Total nodes in graph |
| `num_edges` | INT | | Total edges in graph |
| `max_depth` | INT | | Maximum propagation depth |
| `density` | FLOAT | | Graph density measure |
| `created_at` | DATETIME | DEFAULT NOW() | When graph was built |

#### Table: `graph_nodes`
| Column | Type | Constraints | Description |
|--------|------|-------------|-------------|
| `node_id` | BIGINT | PRIMARY KEY AUTO_INCREMENT | Node record ID |
| `graph_id` | BIGINT | FOREIGN KEY → propagation_graphs | Associated graph |
| `user_id` | VARCHAR(64) | FOREIGN KEY → users | User this node represents |
| `node_index` | INT | NOT NULL | Index in adjacency matrix |
| `features` | BLOB | | Serialized feature vector (32 dims) |
| `depth_level` | INT | | Distance from root node |

#### Table: `graph_edges`
| Column | Type | Constraints | Description |
|--------|------|-------------|-------------|
| `edge_id` | BIGINT | PRIMARY KEY AUTO_INCREMENT | Edge record ID |
| `graph_id` | BIGINT | FOREIGN KEY → propagation_graphs | Associated graph |
| `source_node_id` | BIGINT | FOREIGN KEY → graph_nodes | Source node |
| `target_node_id` | BIGINT | FOREIGN KEY → graph_nodes | Target node |
| `time_diff_seconds` | INT | | Time gap between interactions |
| `edge_weight` | FLOAT | DEFAULT 1.0 | Edge weight for attention |

### 3.3 Model & Training Tables

#### Table: `model_checkpoints`
| Column | Type | Constraints | Description |
|--------|------|-------------|-------------|
| `checkpoint_id` | BIGINT | PRIMARY KEY AUTO_INCREMENT | Checkpoint record ID |
| `experiment_name` | VARCHAR(255) | NOT NULL | Experiment identifier |
| `epoch` | INT | NOT NULL | Training epoch |
| `train_loss` | FLOAT | | Training loss |
| `val_loss` | FLOAT | | Validation loss |
| `val_accuracy` | FLOAT | | Validation accuracy |
| `val_f1` | FLOAT | | Validation F1 score |
| `model_path` | TEXT | | Path to saved weights |
| `is_best` | BOOLEAN | DEFAULT FALSE | Best model flag |
| `created_at` | DATETIME | DEFAULT NOW() | Checkpoint time |

#### Table: `training_history`
| Column | Type | Constraints | Description |
|--------|------|-------------|-------------|
| `history_id` | BIGINT | PRIMARY KEY AUTO_INCREMENT | History record ID |
| `experiment_name` | VARCHAR(255) | NOT NULL | Experiment identifier |
| `epoch` | INT | NOT NULL | Training epoch |
| `metric_name` | VARCHAR(64) | NOT NULL | Metric identifier |
| `metric_value` | FLOAT | NOT NULL | Metric value |
| `phase` | ENUM('train', 'val', 'test') | | Training phase |

#### Table: `experiment_configs`
| Column | Type | Constraints | Description |
|--------|------|-------------|-------------|
| `config_id` | BIGINT | PRIMARY KEY AUTO_INCREMENT | Config record ID |
| `experiment_name` | VARCHAR(255) | UNIQUE NOT NULL | Experiment identifier |
| `bert_model_name` | VARCHAR(255) | | BERT model variant |
| `gnn_num_layers` | INT | | Number of GAT layers |
| `gnn_hidden_dim` | INT | | GNN hidden dimension |
| `fusion_dim` | INT | | Fusion layer dimension |
| `learning_rate` | FLOAT | | Base learning rate |
| `batch_size` | INT | | Training batch size |
| `num_epochs` | INT | | Max training epochs |
| `config_json` | JSON | | Full config as JSON |
| `created_at` | DATETIME | DEFAULT NOW() | Experiment start time |

### 3.4 Evaluation Results Tables

#### Table: `evaluation_results`
| Column | Type | Constraints | Description |
|--------|------|-------------|-------------|
| `result_id` | BIGINT | PRIMARY KEY AUTO_INCREMENT | Result record ID |
| `experiment_name` | VARCHAR(255) | NOT NULL | Experiment identifier |
| `model_name` | VARCHAR(255) | NOT NULL | Model being evaluated |
| `dataset_split` | ENUM('train', 'val', 'test') | | Data split |
| `accuracy` | FLOAT | | Accuracy score |
| `precision_weighted` | FLOAT | | Weighted precision |
| `recall_weighted` | FLOAT | | Weighted recall |
| `f1_weighted` | FLOAT | | Weighted F1 score |
| `f1_macro` | FLOAT | | Macro F1 score |
| `auc_roc` | FLOAT | | AUC-ROC score |
| `inference_time_ms` | FLOAT | | Avg inference time |
| `created_at` | DATETIME | DEFAULT NOW() | Evaluation time |

#### Table: `confusion_matrices`
| Column | Type | Constraints | Description |
|--------|------|-------------|-------------|
| `matrix_id` | BIGINT | PRIMARY KEY AUTO_INCREMENT | Matrix record ID |
| `result_id` | BIGINT | FOREIGN KEY → evaluation_results | Associated result |
| `true_positive` | INT | | TP count |
| `false_positive` | INT | | FP count |
| `true_negative` | INT | | TN count |
| `false_negative` | INT | | FN count |

#### Table: `predictions_log`
| Column | Type | Constraints | Description |
|--------|------|-------------|-------------|
| `prediction_id` | BIGINT | PRIMARY KEY AUTO_INCREMENT | Prediction record ID |
| `article_id` | VARCHAR(64) | FOREIGN KEY → news_articles | Article evaluated |
| `model_name` | VARCHAR(255) | | Model used |
| `predicted_label` | TINYINT | | Predicted class (0/1) |
| `true_label` | TINYINT | | Actual class (0/1) |
| `confidence` | FLOAT | | Prediction confidence |
| `fake_probability` | FLOAT | | P(Fake) |
| `real_probability` | FLOAT | | P(Real) |
| `predicted_at` | DATETIME | DEFAULT NOW() | Prediction timestamp |

---

## 4. Entity Relationship Diagram

```mermaid
erDiagram
    news_articles ||--o{ linguistic_features : has
    news_articles ||--o{ propagation_interactions : generates
    news_articles ||--|| propagation_graphs : has
    users ||--o{ propagation_interactions : performs
    propagation_graphs ||--o{ graph_nodes : contains
    propagation_graphs ||--o{ graph_edges : contains
    graph_nodes }o--|| users : represents
    graph_edges }o--|| graph_nodes : connects_source
    graph_edges }o--|| graph_nodes : connects_target
    experiment_configs ||--o{ model_checkpoints : produces
    experiment_configs ||--o{ training_history : logs
    experiment_configs ||--o{ evaluation_results : generates
    evaluation_results ||--|| confusion_matrices : has
    news_articles ||--o{ predictions_log : receives

    news_articles {
        varchar article_id PK
        text title
        text content
        text cleaned_content
        varchar source
        datetime publish_date
        tinyint label
    }

    users {
        varchar user_id PK
        varchar username
        int followers_count
        boolean verified
        float credibility_score
    }

    propagation_graphs {
        bigint graph_id PK
        varchar article_id FK
        int num_nodes
        int num_edges
        int max_depth
    }

    graph_nodes {
        bigint node_id PK
        bigint graph_id FK
        varchar user_id FK
        int node_index
        blob features
    }

    graph_edges {
        bigint edge_id PK
        bigint graph_id FK
        bigint source_node_id FK
        bigint target_node_id FK
        float edge_weight
    }

    evaluation_results {
        bigint result_id PK
        varchar experiment_name
        varchar model_name
        float accuracy
        float f1_weighted
        float auc_roc
    }
```

---

## 5. Model Architecture Deep Dive

### 5.1 HGNN-BERT Layer Dimensions

| Layer | Input Dim | Output Dim | Parameters | Description |
|-------|-----------|------------|------------|-------------|
| **Text Encoder** |
| BERT Embeddings | vocab_size | 768 | 23M | Token embeddings |
| BERT Encoder (12 layers) | 768 | 768 | 85M | Transformer layers |
| Projection | 768 | 768 | 590K | Output projection |
| **Propagation Encoder** |
| Input Projection | 32 | 256 | 8.4K | Node feature projection |
| GAT Layer 1 | 256 | 256×4 | 526K | Multi-head (4 heads) |
| GAT Layer 2 | 1024 | 256×4 | 2.1M | Multi-head (4 heads) |
| GAT Layer 3 | 1024 | 128 | 131K | Single head output |
| Graph Pooling | 128 | 128 | 16.5K | Attention pooling |
| **Linguistic Encoder** |
| Dense 1 | 8 | 64 | 576 | Feature expansion |
| Dense 2 | 64 | 32 | 2.1K | Feature compression |
| **Fusion Module** |
| Text Projection | 768 | 256 | 197K | Dimension alignment |
| Graph Projection | 128 | 256 | 33K | Dimension alignment |
| Multi-Head Attention | 256 | 256 | 263K | 8-head cross-attention |
| Fusion MLP | 512 | 256 | 262K | Feature combination |
| Gating | 512 | 256 | 131K | Adaptive weighting |
| **Classifier** |
| Dense 1 | 288 | 128 | 37K | Combined features |
| Dense 2 | 128 | 64 | 8.3K | Hidden layer |
| Output | 64 | 2 | 130 | Binary classification |
| **Total** | | | **~110M** | Full model |

### 5.2 Hyperparameter Configuration

| Category | Parameter | Value | Description |
|----------|-----------|-------|-------------|
| **Data** | max_seq_length | 512 | Maximum token sequence |
| | train_ratio | 0.70 | Training data split |
| | val_ratio | 0.15 | Validation data split |
| | test_ratio | 0.15 | Test data split |
| **BERT** | model_name | bert-base-uncased | Pretrained model |
| | hidden_size | 768 | Hidden dimension |
| | freeze_layers | 6 | Frozen early layers |
| | dropout | 0.1 | BERT dropout rate |
| **GNN** | hidden_dim | 256 | GAT hidden dimension |
| | output_dim | 128 | Graph embedding size |
| | num_layers | 3 | Number of GAT layers |
| | num_heads | 4 | Attention heads |
| | dropout | 0.2 | GNN dropout rate |
| **Fusion** | fusion_dim | 256 | Fusion output dimension |
| | num_heads | 8 | Cross-attention heads |
| | dropout | 0.3 | Fusion dropout rate |
| **Training** | batch_size | 32 | Training batch size |
| | bert_lr | 2e-5 | BERT learning rate |
| | gnn_lr | 1e-3 | GNN learning rate |
| | weight_decay | 0.01 | L2 regularization |
| | num_epochs | 50 | Maximum epochs |
| | patience | 10 | Early stopping patience |
| | gradient_clip | 1.0 | Max gradient norm |

---

## 6. Data Flow Summary

```
Raw Data Input
      │
      ▼
┌─────────────────────────────────────────────────────────────┐
│                   DATA PREPROCESSING                         │
│  ┌─────────────┐  ┌──────────────┐  ┌───────────────────┐  │
│  │ Text Clean  │  │ Feature Ext. │  │ Graph Build      │   │
│  │ • lowercase │  │ • word_count │  │ • nodes (users)  │   │
│  │ • remove URL│  │ • word_ratio │  │ • edges (shares) │   │
│  │ • lemmatize │  │ • caps_ratio │  │ • time features  │   │
│  └──────┬──────┘  └──────┬───────┘  └────────┬──────────┘  │
└─────────┼────────────────┼───────────────────┼──────────────┘
          │                │                   │
          ▼                ▼                   ▼
┌─────────────────┐ ┌───────────────┐ ┌───────────────────────┐
│  BERT Tokenizer │ │ Ling Features │ │   Graph Tensor        │
│  input_ids [512]│ │   [8 dims]    │ │ nodes [N, 32]         │
│  mask [512]     │ │               │ │ edges [2, E]          │
└────────┬────────┘ └───────┬───────┘ └───────────┬───────────┘
         │                  │                     │
         ▼                  ▼                     ▼
┌────────────────┐ ┌────────────────┐ ┌───────────────────────┐
│  Text Encoder  │ │ Ling Encoder   │ │  Propagation Encoder  │
│  BERT + Proj   │ │ MLP (8→32)     │ │  3× GAT + Pool        │
│  [768 dims]    │ │ [32 dims]      │ │  [128 dims]           │
└───────┬────────┘ └───────┬────────┘ └───────────┬───────────┘
        │                  │                      │
        └──────────────────┼──────────────────────┘
                           │
                           ▼
                ┌──────────────────────┐
                │   Attention Fusion   │
                │  Multi-Head (8×32)   │
                │  + Gating Mechanism  │
                │  [256 dims]          │
                └──────────┬───────────┘
                           │
                           ▼
                ┌──────────────────────┐
                │  Concat + Classify   │
                │  [256 + 32 = 288]    │
                │  → 128 → 64 → 2      │
                └──────────┬───────────┘
                           │
                           ▼
                   [Fake, Real] probs
```

---

## 7. Baseline Comparison Models

| Model | Type | Description | Parameters |
|-------|------|-------------|------------|
| Logistic Regression | Traditional ML | TF-IDF + Linear | ~10K |
| SVM (RBF) | Traditional ML | TF-IDF + Kernel | ~50K |
| Random Forest | Traditional ML | TF-IDF + Trees | ~100K |
| Gradient Boosting | Traditional ML | TF-IDF + Boosting | ~150K |
| Naive Bayes | Traditional ML | TF-IDF + Probabilistic | ~30K |
| TextCNN | Deep Learning | Embedding + Conv | ~3M |
| LSTM | Deep Learning | Embedding + LSTM | ~4M |
| BiLSTM | Deep Learning | Embedding + BiLSTM | ~8M |
| BERT-Only | Deep Learning | BERT + Classifier | ~110M |
| GNN-Only | Deep Learning | Graph + Classifier | ~3M |
| **HGNN-BERT** | **Proposed** | **BERT + GAT + Fusion** | **~110M** |

---

## 8. File Structure Reference

```
FakeNewsDetection/
├── data/
│   ├── raw/                    # Original datasets
│   └── processed/              # Preprocessed data files
├── docs/
│   ├── case_study.md          # Case study documentation
│   ├── paper_draft_template.md # Research paper template
│   └── architecture_analysis.md # This document
├── models/
│   └── checkpoints/           # Saved model weights
├── notebooks/                  # Jupyter notebooks
├── results/
│   └── visualizations/        # Generated plots
├── src/
│   ├── config.py              # Configuration management
│   ├── data_preprocessing.py  # Data loading & preprocessing
│   ├── proposed_model.py      # HGNN-BERT implementation
│   ├── baseline_models.py     # Baseline model implementations
│   ├── train.py               # Training pipeline
│   ├── comparative_analysis.py# Model comparison
│   ├── visualizations.py      # Plotting utilities
│   ├── utils.py               # Helper functions
│   └── main.py                # Main entry point
├── requirements.txt           # Python dependencies
└── README.md                  # Project overview
```

---

*Document generated: March 2, 2026*
*Project: HGNN-BERT Fake News Detection*
