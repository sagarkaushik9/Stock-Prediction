# api/app.py — CRASH PROOF VERSION

from flask import Flask, request, jsonify
from flask_cors import CORS
import sys
import os
import traceback
from datetime import datetime

ROOT = "C:/Users/sagar/Documents/stock-prediction"
sys.path.append(ROOT)
sys.path.append(f"{ROOT}/api")

app  = Flask(__name__)
CORS(app)

AVAILABLE_STOCKS = [
    "AAPL", "TSLA", "MSFT", "GOOGL",
    "AMZN", "META", "NVDA", "NFLX"
]

# ── Load predictor safely ─────────────────────────
print("Loading predictor module...")
try:
    from predictor import predict_lstm, predict_linear
    PREDICTOR_LOADED = True
    print("Predictor loaded OK!")
except Exception as e:
    PREDICTOR_LOADED = False
    PREDICTOR_ERROR  = str(e)
    print(f"Predictor load FAILED: {e}")
    print("API will run but predictions won't work")
    print("Fix predictor.py and restart Flask")

# ── Routes ────────────────────────────────────────
@app.route('/')
def home():
    return jsonify({
        'name':             'Stock Prediction API',
        'version':          '1.0.0',
        'status':           'running',
        'predictor_loaded': PREDICTOR_LOADED,
        'time':             datetime.now().isoformat()
    })

@app.route('/health')
def health():
    return jsonify({
        'status':           'healthy',
        'predictor_loaded': PREDICTOR_LOADED,
        'timestamp': datetime.now().isoformat(),
        'models':           ['lstm', 'linear']
    })

@app.route('/stocks')
def get_stocks():
    return jsonify({
        'stocks':   AVAILABLE_STOCKS,
        'count':    len(AVAILABLE_STOCKS),
        'exchange': 'NSE',
        'currency': 'INR'
    })

@app.route('/predict', methods=['POST'])
def predict_post():
    """POST /predict with full error handling."""

    # Check predictor loaded
    if not PREDICTOR_LOADED:
        return jsonify({
            'error': f'Predictor not loaded: '
                     f'{PREDICTOR_ERROR}'
        }), 500

    # Get request data
    try:
        data = request.get_json()
        if not data:
            return jsonify({
                'error': 'No JSON body!'
            }), 400
    except Exception as e:
        return jsonify({
            'error': f'Bad request: {str(e)}'
        }), 400

    ticker = data.get('ticker','').upper()
    model  = data.get('model','lstm').lower()

    # Validate
    if not ticker:
        return jsonify({
            'error': 'ticker required!'
        }), 400

    if ticker not in AVAILABLE_STOCKS:
        return jsonify({
            'error':     f'{ticker} not available',
            'available': AVAILABLE_STOCKS
        }), 400

    if model not in ['lstm','linear']:
        return jsonify({
            'error': "model must be lstm or linear"
        }), 400

    # Predict with full error catching
    try:
        print(f"Predicting {ticker} using {model}...")
        if model == 'lstm':
            result = predict_lstm(ticker)
        else:
            result = predict_linear(ticker)

        print(f"Result: {result}")

        if 'error' in result:
            return jsonify(result), 500

        return jsonify(result)

    except Exception as e:
        # Print full traceback to Anaconda Prompt
        print(f"\nPREDICTION ERROR:")
        traceback.print_exc()
        return jsonify({
            'error':   str(e),
            'details': traceback.format_exc()
        }), 500

@app.route('/predict/<ticker>')
def predict_get(ticker):
    """GET /predict/RELIANCE"""
    ticker = ticker.upper()

    if not PREDICTOR_LOADED:
        return jsonify({
            'error': 'Predictor not loaded!'
        }), 500

    if ticker not in AVAILABLE_STOCKS:
        return jsonify({
            'error':     f'{ticker} not available',
            'available': AVAILABLE_STOCKS
        }), 400

    try:
        print(f"GET prediction for {ticker}...")
        result = predict_lstm(ticker)
        print(f"Result: {result}")

        if 'error' in result:
            return jsonify(result), 500

        return jsonify(result)

    except Exception as e:
        print(f"\nGET PREDICTION ERROR:")
        traceback.print_exc()
        return jsonify({
            'error':   str(e),
            'details': traceback.format_exc()
        }), 500

@app.route('/compare/<ticker>')
def compare(ticker):
    """GET /compare/RELIANCE"""
    ticker = ticker.upper()

    if ticker not in AVAILABLE_STOCKS:
        return jsonify({
            'error': f'{ticker} not available'
        }), 400

    try:
        lstm_r   = predict_lstm(ticker)
        linear_r = predict_linear(ticker)
        return jsonify({
            'ticker': ticker,
            'lstm':   lstm_r,
            'linear': linear_r
        })
    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

# ── Run ───────────────────────────────────────────
if __name__ == '__main__':
    print("="*45)
    print("  Stock Prediction API v1.0")
    print("="*45)
    print(f"  URL     : http://localhost:5000")
    print(f"  Stocks  : {len(AVAILABLE_STOCKS)}")
    print(f"  Predictor: {'OK' if PREDICTOR_LOADED else 'FAILED'}")
    print("="*45)
    app.run(
        debug=False,  # False prevents double loading
        host='0.0.0.0',
        port=5000
    )