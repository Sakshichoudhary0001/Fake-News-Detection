"""
Flask API Server for HGNN-BERT Fake News Detection

This server provides REST API endpoints for the fake news detection model.
It loads the trained model and exposes prediction endpoints for the frontend.

Usage:
    python api.py

The server runs on http://localhost:5000 by default.
"""

import os
import sys
from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_cors import CORS
import random
from datetime import datetime

# Try to import optional dependencies
try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

# Add parent directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))

try:
    from config import Config, get_config
    from proposed_model import HGNN_BERT, create_model
    from transformers import BertTokenizer
    MODELS_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Could not import model modules: {e}")
    MODELS_AVAILABLE = False

app = Flask(__name__, 
            static_folder='static',
            template_folder='templates')
CORS(app)

# Global variables
model = None
tokenizer = None
config = None
device = None


def load_model():
    """Load the trained model and tokenizer"""
    global model, tokenizer, config, device
    
    if not MODELS_AVAILABLE or not TORCH_AVAILABLE:
        print("Model modules not available. Running in demo mode.")
        return False
    
    try:
        # Get configuration
        config = get_config()
        
        # Set device
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {device}")
        
        # Load tokenizer
        tokenizer = BertTokenizer.from_pretrained(config.model.bert_model_name)
        print(f"Loaded tokenizer: {config.model.bert_model_name}")
        
        # Check for saved model
        model_path = os.path.join(
            os.path.dirname(__file__), 
            '..', 'models', 'best_model.pt'
        )
        
        if os.path.exists(model_path):
            # Load saved model
            model = create_model(config)
            model.load_state_dict(torch.load(model_path, map_location=device))
            model.to(device)
            model.eval()
            print(f"Loaded model from {model_path}")
            return True
        else:
            print(f"No saved model found at {model_path}. Running in demo mode.")
            return False
            
    except Exception as e:
        print(f"Error loading model: {e}")
        return False


def predict_text(text: str) -> dict:
    """
    Make prediction on input text
    
    Args:
        text: News article text to classify
        
    Returns:
        Dictionary with prediction results
    """
    global model, tokenizer, config, device
    
    # Demo mode - return simulated results when model not available
    if model is None or tokenizer is None:
        return demo_predict(text)
    
    try:
        # Tokenize
        encoding = tokenizer(
            text,
            max_length=config.data.max_seq_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        input_ids = encoding['input_ids'].to(device)
        attention_mask = encoding['attention_mask'].to(device)
        
        # Predict
        with torch.no_grad():
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
            
            # Get probabilities
            probabilities = torch.softmax(outputs['logits'], dim=1)
            prediction = torch.argmax(probabilities, dim=1).item()
            confidence = probabilities[0][prediction].item()
            
            # Get individual class probabilities
            fake_prob = probabilities[0][0].item()
            real_prob = probabilities[0][1].item()
        
        return {
            'prediction': 'FAKE' if prediction == 0 else 'REAL',
            'confidence': confidence,
            'fake_probability': fake_prob,
            'real_probability': real_prob,
            'model_used': 'HGNN-BERT',
            'timestamp': datetime.now().isoformat()
        }
        
    except Exception as e:
        return {
            'error': str(e),
            'prediction': None,
            'confidence': None
        }


def demo_predict(text: str) -> dict:
    """
    Demo prediction when model is not loaded
    Uses simple heuristics for demonstration purposes
    """
    # Simple heuristics for demo
    text_lower = text.lower()
    
    # Indicators of potentially fake news (simplified heuristics)
    fake_indicators = [
        'breaking:', 'shocking', 'you won\'t believe', 'secret', 
        'they don\'t want you to know', 'miracle', 'conspiracy',
        '!!!', 'exposed', 'scandal', 'urgent', 'share now'
    ]
    
    # Count indicators
    fake_count = sum(1 for indicator in fake_indicators if indicator in text_lower)
    
    # Word count check
    word_count = len(text.split())
    
    # Very short texts are suspicious
    if word_count < 20:
        fake_count += 1
    
    # Calculate fake probability based on heuristics
    base_fake_prob = min(0.3 + (fake_count * 0.15), 0.95)
    
    # Add some randomness for demo
    random.seed(hash(text) % 2**32)
    noise = random.uniform(-0.1, 0.1)
    fake_prob = max(0.05, min(0.95, base_fake_prob + noise))
    real_prob = 1 - fake_prob
    
    prediction = 'FAKE' if fake_prob > 0.5 else 'REAL'
    confidence = fake_prob if prediction == 'FAKE' else real_prob
    
    return {
        'prediction': prediction,
        'confidence': round(confidence, 4),
        'fake_probability': round(fake_prob, 4),
        'real_probability': round(real_prob, 4),
        'model_used': 'Demo Mode (Heuristics)',
        'timestamp': datetime.now().isoformat(),
        'note': 'Model not loaded. Using demo mode with simple heuristics.'
    }


# Routes
@app.route('/')
def index():
    """Serve the main page"""
    return render_template('index.html')


@app.route('/api/predict', methods=['POST'])
def api_predict():
    """
    Prediction endpoint
    
    Request JSON:
        {
            "text": "News article text to classify"
        }
        
    Response JSON:
        {
            "prediction": "FAKE" or "REAL",
            "confidence": float,
            "fake_probability": float,
            "real_probability": float,
            "model_used": string,
            "timestamp": string
        }
    """
    try:
        data = request.get_json()
        
        if not data or 'text' not in data:
            return jsonify({'error': 'No text provided'}), 400
        
        text = data['text'].strip()
        
        if len(text) < 10:
            return jsonify({'error': 'Text too short. Please provide more content.'}), 400
        
        result = predict_text(text)
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'device': str(device) if device else 'N/A',
        'timestamp': datetime.now().isoformat()
    })


@app.route('/api/info', methods=['GET'])
def model_info():
    """Get model information"""
    info = {
        'name': 'HGNN-BERT',
        'description': 'Hybrid Graph Neural Network with BERT for Fake News Detection',
        'version': '1.0.0',
        'model_loaded': model is not None,
        'features': [
            'BERT-based semantic text encoding',
            'Graph Attention Networks for propagation analysis',
            'Multi-head attention fusion',
            'Linguistic feature integration'
        ]
    }
    
    if model is not None and config is not None:
        info['config'] = {
            'bert_model': config.model.bert_model_name,
            'max_seq_length': config.data.max_seq_length,
            'num_classes': config.model.num_classes
        }
    
    return jsonify(info)


@app.route('/static/<path:filename>')
def serve_static(filename):
    """Serve static files"""
    return send_from_directory(app.static_folder, filename)


def main():
    """Main entry point"""
    print("\n" + "="*60)
    print("HGNN-BERT Fake News Detection API Server")
    print("="*60 + "\n")
    
    # Try to load the model
    model_loaded = load_model()
    
    if model_loaded:
        print("\n✓ Model loaded successfully!")
    else:
        print("\n⚠ Running in demo mode (model not loaded)")
        print("  Train the model first using: python src/main.py --mode train")
    
    print("\n" + "-"*60)
    print("Starting server...")
    print("API available at: http://localhost:5000")
    print("Press Ctrl+C to stop")
    print("-"*60 + "\n")
    
    # Run the server
    app.run(
        host='0.0.0.0',
        port=5000,
        debug=True
    )


if __name__ == '__main__':
    main()
