# Stock Predictor Pro v2.0 — Production Package

Files added/updated:
- stock_predictor_v2.py  (main app with Forecast, Backtest & Calibration and About pages)
- Dockerfile
- .github/workflows/ci.yml  (CI: install deps, smoke test)
- requirements.txt
- start.sh

## How to run locally
1. unzip package
2. create venv, activate, pip install -r requirements.txt
3. add .streamlit/secrets.toml with FMP_API_KEY if desired
4. run: ./start.sh or streamlit run stock_predictor_v2.py

## Docker (optional)
Build: docker build -t stock_predictor_v2:latest .
Run: docker run -p 8501:8501 -e PORT=8501 stock_predictor_v2:latest
