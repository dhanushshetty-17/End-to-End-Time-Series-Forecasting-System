import os
import pandas as pd
import numpy as np
from datetime import timedelta
from app.config.settings import settings
from app.utils.data_processing import fetch_and_clean_data
from app.utils.feature_engineering import create_features
from app.models.arima_model import SARIMAModel
from app.models.prophet_model import ProphetModel
from app.models.xgboost_model import XGBoostModel
from app.models.lstm_model import LSTMModel

def get_best_model_name(state: str) -> str:
    path = os.path.join(settings.model_save_path, f"best_model_{state}.txt")
    if not os.path.exists(path):
        return "Prophet" # fallback
    with open(path, "r") as f:
        return f.read().strip()

def load_model_for_state(state: str, model_name: str):
    if model_name == "SARIMA":
        model = SARIMAModel(state)
    elif model_name == "Prophet":
        model = ProphetModel(state)
    elif model_name == "XGBoost":
        model = XGBoostModel(state)
    elif model_name == "LSTM":
        model = LSTMModel(state)
    else:
        raise ValueError("Unknown model")
    model.load()
    return model

def generate_forecast(state: str, horizon_weeks: int = settings.forecast_horizon):
    raw_df = fetch_and_clean_data()
    state_df = raw_df[raw_df[settings.state_column] == state].copy()
    
    if state_df.empty:
        raise ValueError(f"No data for state {state}")
        
    model_name = get_best_model_name(state)
    model = load_model_for_state(state, model_name)
    
    # Generate future dates (daily)
    last_date = state_df[settings.date_column].max()
    horizon_days = horizon_weeks * 7
    future_dates = [last_date + timedelta(days=i) for i in range(1, horizon_days + 1)]
    
    if model_name in ["SARIMA", "Prophet"]:
        # Direct forecasting
        future_df = pd.DataFrame({
            settings.date_column: future_dates,
            settings.state_column: [state] * horizon_days
        })
        # Add holidays for Prophet
        import holidays
        us_holidays = holidays.US()
        future_df['is_holiday'] = future_df[settings.date_column].apply(lambda x: 1 if x in us_holidays else 0)
        
        preds = model.predict(future_df)
        future_df[settings.target_column] = preds
        future_df['Model'] = model_name
        return future_df[[settings.date_column, settings.target_column, 'Model']].to_dict(orient='records')
    
    else:
        # Autoregressive forecasting for XGBoost/LSTM
        # We need to append step by step to recalculate lags
        current_df = state_df.copy()
        
        for dt in future_dates:
            # Append empty row
            new_row = pd.DataFrame({
                settings.date_column: [dt],
                settings.state_column: [state],
                settings.target_column: [np.nan]
            })
            current_df = pd.concat([current_df, new_row], ignore_index=True)
            
            # Recalculate features for the whole df to get the last row's features correctly
            feat_df = create_features(current_df)
            last_feat = feat_df.iloc[[-1]]
            
            pred = model.predict(last_feat)[0]
            current_df.loc[current_df.index[-1], settings.target_column] = pred
            
        future_df = current_df.tail(horizon_days).copy()
        future_df['Model'] = model_name
        return future_df[[settings.date_column, settings.target_column, 'Model']].to_dict(orient='records')
