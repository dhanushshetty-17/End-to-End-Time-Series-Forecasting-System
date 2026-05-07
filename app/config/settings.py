import os
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    app_name: str = "ForecastingAPI"
    debug: bool = True
    model_save_path: str = "./trained_models"
    data_path: str = "./data"
    reports_path: str = "./reports"
    forecast_horizon: int = 8
    target_column: str = "Total"
    date_column: str = "Date"
    state_column: str = "State"

    class Config:
        env_file = ".env"

settings = Settings()
