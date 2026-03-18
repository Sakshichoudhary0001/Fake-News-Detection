/**
 * HGNN-BERT Fake News Detection - Frontend Application
 * 
 * Handles user interactions, API calls, and result display
 */

// DOM Elements
const newsTextArea = document.getElementById('newsText');
const analyzeBtn = document.getElementById('analyzeBtn');
const clearBtn = document.getElementById('clearBtn');
const charCount = document.getElementById('charCount');
const wordCount = document.getElementById('wordCount');
const loadingSection = document.getElementById('loadingSection');
const resultsSection = document.getElementById('resultsSection');
const errorSection = document.getElementById('errorSection');
const modelStatus = document.getElementById('modelStatus');

// Result elements
const verdictCard = document.getElementById('verdictCard');
const verdictIcon = document.getElementById('verdictIcon');
const verdictValue = document.getElementById('verdictValue');
const confidenceValue = document.getElementById('confidenceValue');
const confidenceBadge = document.getElementById('confidenceBadge');
const fakeProbValue = document.getElementById('fakeProbValue');
const realProbValue = document.getElementById('realProbValue');
const fakeProbBar = document.getElementById('fakeProbBar');
const realProbBar = document.getElementById('realProbBar');
const modelUsed = document.getElementById('modelUsed');
const timestamp = document.getElementById('timestamp');
const noteSection = document.getElementById('noteSection');
const noteText = document.getElementById('noteText');
const errorMessage = document.getElementById('errorMessage');

// API Base URL
const API_BASE = '';

// Initialize
document.addEventListener('DOMContentLoaded', () => {
    checkServerHealth();
    setupEventListeners();
});

/**
 * Set up event listeners
 */
function setupEventListeners() {
    // Text area input
    newsTextArea.addEventListener('input', updateCounts);
    
    // Analyze button
    analyzeBtn.addEventListener('click', analyzeNews);
    
    // Clear button
    clearBtn.addEventListener('click', clearAll);
    
    // Sample cards
    document.querySelectorAll('.sample-card').forEach(card => {
        card.addEventListener('click', () => {
            const text = card.querySelector('p').textContent;
            newsTextArea.value = text;
            updateCounts();
            newsTextArea.focus();
        });
    });
    
    // Enter key in textarea (Ctrl+Enter to submit)
    newsTextArea.addEventListener('keydown', (e) => {
        if (e.ctrlKey && e.key === 'Enter') {
            analyzeNews();
        }
    });
}

/**
 * Update character and word counts
 */
function updateCounts() {
    const text = newsTextArea.value;
    charCount.textContent = text.length;
    wordCount.textContent = text.trim() ? text.trim().split(/\s+/).length : 0;
}

/**
 * Check server health and model status
 */
async function checkServerHealth() {
    const statusText = modelStatus.querySelector('.status-text');
    const statusDot = modelStatus.querySelector('.status-dot');
    
    try {
        const response = await fetch(`${API_BASE}/api/health`);
        const data = await response.json();
        
        if (data.status === 'healthy') {
            if (data.model_loaded) {
                statusText.textContent = 'Model Ready';
                modelStatus.classList.add('online');
                modelStatus.classList.remove('demo');
            } else {
                statusText.textContent = 'Demo Mode';
                modelStatus.classList.add('demo');
                modelStatus.classList.remove('online');
            }
        } else {
            statusText.textContent = 'Server Error';
            modelStatus.classList.remove('online', 'demo');
        }
    } catch (error) {
        statusText.textContent = 'Disconnected';
        modelStatus.classList.remove('online', 'demo');
        console.error('Health check failed:', error);
    }
}

/**
 * Analyze news article
 */
async function analyzeNews() {
    const text = newsTextArea.value.trim();
    
    // Validation
    if (!text) {
        showError('Please enter some text to analyze.');
        return;
    }
    
    if (text.length < 10) {
        showError('Please enter at least 10 characters.');
        return;
    }
    
    // Show loading
    showLoading();
    
    try {
        const response = await fetch(`${API_BASE}/api/predict`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({ text }),
        });
        
        const data = await response.json();
        
        if (response.ok) {
            if (data.error) {
                showError(data.error);
            } else {
                showResults(data);
            }
        } else {
            showError(data.error || 'An error occurred while analyzing the text.');
        }
    } catch (error) {
        console.error('Analysis failed:', error);
        showError('Failed to connect to the server. Please make sure the API is running.');
    }
}

/**
 * Show loading state
 */
function showLoading() {
    analyzeBtn.disabled = true;
    loadingSection.style.display = 'block';
    resultsSection.style.display = 'none';
    errorSection.style.display = 'none';
}

/**
 * Show results
 */
function showResults(data) {
    loadingSection.style.display = 'none';
    errorSection.style.display = 'none';
    analyzeBtn.disabled = false;
    
    const isFake = data.prediction === 'FAKE';
    
    // Update verdict card
    verdictCard.className = 'verdict-card ' + (isFake ? 'fake' : 'real');
    verdictIcon.innerHTML = isFake 
        ? '<i class="fas fa-times-circle"></i>'
        : '<i class="fas fa-check-circle"></i>';
    verdictValue.textContent = data.prediction;
    
    // Confidence
    const confidencePercent = (data.confidence * 100).toFixed(1);
    confidenceValue.textContent = confidencePercent + '%';
    
    // Probability bars
    const fakePercent = (data.fake_probability * 100).toFixed(1);
    const realPercent = (data.real_probability * 100).toFixed(1);
    
    fakeProbValue.textContent = fakePercent + '%';
    realProbValue.textContent = realPercent + '%';
    
    // Animate probability bars
    setTimeout(() => {
        fakeProbBar.style.width = fakePercent + '%';
        realProbBar.style.width = realPercent + '%';
    }, 100);
    
    // Details
    modelUsed.textContent = data.model_used || 'HGNN-BERT';
    timestamp.textContent = formatTimestamp(data.timestamp);
    
    // Note (if in demo mode)
    if (data.note) {
        noteSection.style.display = 'flex';
        noteText.textContent = data.note;
    } else {
        noteSection.style.display = 'none';
    }
    
    // Show results section
    resultsSection.style.display = 'block';
    
    // Scroll to results
    resultsSection.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

/**
 * Show error
 */
function showError(message) {
    loadingSection.style.display = 'none';
    resultsSection.style.display = 'none';
    analyzeBtn.disabled = false;
    
    errorMessage.textContent = message;
    errorSection.style.display = 'flex';
    
    // Hide error after 5 seconds
    setTimeout(() => {
        errorSection.style.display = 'none';
    }, 5000);
}

/**
 * Clear all
 */
function clearAll() {
    newsTextArea.value = '';
    updateCounts();
    resultsSection.style.display = 'none';
    errorSection.style.display = 'none';
    
    // Reset probability bars
    fakeProbBar.style.width = '0%';
    realProbBar.style.width = '0%';
    
    newsTextArea.focus();
}

/**
 * Format timestamp
 */
function formatTimestamp(isoString) {
    if (!isoString) return '--';
    
    const date = new Date(isoString);
    return date.toLocaleString('en-US', {
        month: 'short',
        day: 'numeric',
        year: 'numeric',
        hour: '2-digit',
        minute: '2-digit',
        second: '2-digit'
    });
}

/**
 * Utility: Debounce function
 */
function debounce(func, wait) {
    let timeout;
    return function executedFunction(...args) {
        const later = () => {
            clearTimeout(timeout);
            func(...args);
        };
        clearTimeout(timeout);
        timeout = setTimeout(later, wait);
    };
}

// Periodic health check (every 30 seconds)
setInterval(checkServerHealth, 30000);
