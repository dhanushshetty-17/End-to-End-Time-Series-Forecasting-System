import pandas as pd
import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX
from app.config.settings import settings
import joblib
import os

class SARIMAModel:
    def __init__(self, state_name):
        self.state_name = state_name
        self.model = None
        self.model_fit = None
        # Assuming weekly seasonality on daily data (s=7)
        self.order = (1, 1, 1)
        self.seasonal_order = (1, 1, 1, 7)

    def train(self, train_df: pd.DataFrame):
        # We only need the target column ordered by date
        ts_data = train_df.set_index(settings.date_column)[settings.target_column].sort_index()
        
        self.model = SARIMAX(ts_data, order=self.order, seasonal_order=self.seasonal_order, enforce_stationarity=False, enforce_invertibility=False)
        self.model_fit = self.model.fit(disp=False)

    def predict(self, test_df: pd.DataFrame) -> np.ndarray:
        # Predict the exact number of steps as the test_df length
        steps = len(test_df)
        forecast = self.model_fit.forecast(steps=steps)
        return forecast.values

    def save(self):
        os.makedirs(settings.model_save_path, exist_ok=True)
        path = os.path.join(settings.model_save_path, f"sarima_{self.state_name}.pkl")
        joblib.dump(self.model_fit, path)

    def load(self):
        path = os.path.join(settings.model_save_path, f"sarima_{self.state_name}.pkl")
        self.model_fit = joblib.load(path)
