import pandas as pd
import numpy as np
from prophet import Prophet
from app.config.settings import settings
import joblib
import os

class ProphetModel:
    def __init__(self, state_name):
        self.state_name = state_name
        self.model = None

    def train(self, train_df: pd.DataFrame):
        # Prophet requires 'ds' and 'y' columns
        df = train_df[[settings.date_column, settings.target_column, 'is_holiday']].copy()
        df.rename(columns={settings.date_column: 'ds', settings.target_column: 'y'}, inplace=True)
        
        self.model = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False)
        self.model.add_regressor('is_holiday')
        self.model.fit(df)

    def predict(self, test_df: pd.DataFrame) -> np.ndarray:
        df = test_df[[settings.date_column, 'is_holiday']].copy()
        df.rename(columns={settings.date_column: 'ds'}, inplace=True)
        forecast = self.model.predict(df)
        return forecast['yhat'].values

    def save(self):
        os.makedirs(settings.model_save_path, exist_ok=True)
        path = os.path.join(settings.model_save_path, f"prophet_{self.state_name}.pkl")
        # joblib works for Prophet objects in python
        joblib.dump(self.model, path)

    def load(self):
        path = os.path.join(settings.model_save_path, f"prophet_{self.state_name}.pkl")
        self.model = joblib.load(path)
