# HGNN-BERT Frontend

A modern web interface for the HGNN-BERT Fake News Detection system.

## Features

- **Real-time Analysis**: Analyze news articles with a single click
- **Visual Results**: Clean display of prediction results with confidence scores
- **Probability Distribution**: Visual breakdown of fake/real probabilities
- **Sample Articles**: Try pre-loaded examples to test the system
- **Responsive Design**: Works on desktop and mobile devices
- **Demo Mode**: Works even without a trained model (using heuristics)

## Project Structure

```
frontend/
├── api.py                 # Flask API server
├── static/
│   ├── css/
│   │   └── style.css      # Stylesheet
│   └── js/
│       └── app.js         # Frontend JavaScript
├── templates/
│   └── index.html         # Main HTML page
└── README.md              # This file
```

## Getting Started

### Prerequisites

Make sure you have the required dependencies installed:

```bash
pip install flask flask-cors transformers torch
```

Or install all project dependencies:

```bash
cd FakeNewsDetection
pip install -r requirements.txt
```

### Running the Server

1. Navigate to the frontend directory:
   ```bash
   cd frontend
   ```

2. Start the Flask server:
   ```bash
   python api.py
   ```

3. Open your browser and go to:
   ```
   http://localhost:5000
   ```

## API Endpoints

### `GET /`
Serves the main web interface.

### `POST /api/predict`
Analyzes text for fake news detection.

**Request:**
```json
{
    "text": "News article text to analyze"
}
```

**Response:**
```json
{
    "prediction": "FAKE" or "REAL",
    "confidence": 0.95,
    "fake_probability": 0.95,
    "real_probability": 0.05,
    "model_used": "HGNN-BERT",
    "timestamp": "2026-03-02T10:30:00"
}
```

### `GET /api/health`
Health check endpoint.

**Response:**
```json
{
    "status": "healthy",
    "model_loaded": true,
    "device": "cuda",
    "timestamp": "2026-03-02T10:30:00"
}
```

### `GET /api/info`
Get model information.

**Response:**
```json
{
    "name": "HGNN-BERT",
    "description": "Hybrid Graph Neural Network with BERT for Fake News Detection",
    "version": "1.0.0",
    "model_loaded": true,
    "features": [...]
}
```

## Demo Mode

If no trained model is found, the system runs in demo mode using simple heuristics to simulate predictions. This allows you to test the interface without training a model first.

To use the full model:
1. Train the model using `python src/main.py --mode train`
2. Restart the frontend server

## Technologies Used

- **Backend**: Flask, Flask-CORS
- **Frontend**: HTML5, CSS3, JavaScript (ES6+)
- **Styling**: Custom CSS with CSS Variables
- **Icons**: Font Awesome 6
- **Fonts**: Inter (Google Fonts)

## Screenshots

The interface features:
- Clean modern design with gradient background
- Intuitive text input area
- Visual verdict display (color-coded)
- Animated probability bars
- Sample article cards for quick testing

## Notes

- The server runs on port 5000 by default
- CORS is enabled for development
- For production, configure proper security settings
