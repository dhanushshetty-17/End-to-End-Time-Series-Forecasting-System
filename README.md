# End-to-End Time Series Forecasting System with API

This project provides a complete production-ready forecasting backend service to train, evaluate, and deploy multiple Time Series Forecasting Models (SARIMA, Prophet, XGBoost, LSTM) for state-wise sales forecasting.

## Architecture
The system consists of:
- **FastAPI Backend**: Exposes REST endpoints to train models, evaluate them, and fetch forecasts.
- **Data Pipeline**: Automatically fetches the dataset from a provided URL, cleans it, aggregates by state and date, handles missing values, and generates robust features (lags, rolling stats, calendar dates, holidays).
- **ML Pipeline**: A chronological split is used to train SARIMA, Prophet, XGBoost, and LSTM. The best model is chosen based on lowest RMSE.
- **Storage**: Trained models and scalers are saved locally in the `trained_models` directory.

## Setup Instructions

### 1. Requirements
Ensure you have Python 3.9+ installed.

### 2. Create Virtual Environment
```bash
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Linux/Mac:
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Running the API
Start the FastAPI server:
```bash
uvicorn app.main:app --reload
```
The API will be available at `http://localhost:8000`.
You can view the Swagger UI documentation at `http://localhost:8000/docs`.

## API Endpoints

- `GET /health` : Health check.
- `POST /train` : Triggers the training pipeline in the background. Note: Data is automatically fetched and models are trained for all states.
- `GET /models` : Returns a comparison report of all trained models (RMSE, MAE, MAPE).
- `GET /forecast/{state}` : Forecasts the next 8 weeks for a specific state using its best model.
- `GET /forecast-all` : Returns forecasts for all states.
- `POST /retrain` : Re-runs the training pipeline.

## Example API Responses

**GET /forecast/California**
```json
{
  "state": "California",
  "forecast": [
    {
      "Date": "2024-01-01",
      "Total": 450000000.0,
      "Model": "XGBoost"
    },
    ...
  ]
}
```

## Screenshots Placeholders

- *[Insert Actual vs Predicted Plot here]*
- *[Insert Trend Analysis here]*
- *[Insert Seasonal Decomposition here]*
- *[Insert Future Forecast Plot here]*
