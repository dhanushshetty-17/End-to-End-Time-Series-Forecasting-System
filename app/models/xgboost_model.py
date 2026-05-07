import pandas as pd
import numpy as np
import xgboost as xgb
from app.config.settings import settings
import joblib
import os

class XGBoostModel:
    def __init__(self, state_name):
        self.state_name = state_name
        self.model = xgb.XGBRegressor(objective='reg:squarederror', n_estimators=100, learning_rate=0.1)
        self.features = ['day_of_week', 'week', 'month', 'quarter', 'year', 'is_weekend', 'is_holiday',
                         'lag_1', 'lag_7', 'lag_30', 'rolling_mean_7', 'rolling_std_7']

    def train(self, train_df: pd.DataFrame):
        X = train_df[self.features]
        y = train_df[settings.target_column]
        self.model.fit(X, y)

    def predict(self, test_df: pd.DataFrame) -> np.ndarray:
        X = test_df[self.features]
        return self.model.predict(X)

    def save(self):
        os.makedirs(settings.model_save_path, exist_ok=True)
        path = os.path.join(settings.model_save_path, f"xgboost_{self.state_name}.json")
        self.model.save_model(path)

    def load(self):
        path = os.path.join(settings.model_save_path, f"xgboost_{self.state_name}.json")
        self.model.load_model(path)
