from fastapi import APIRouter, HTTPException, BackgroundTasks
from app.models.pipeline import run_pipeline
from app.services.forecasting import generate_forecast
from app.config.settings import settings
import pandas as pd
import os

router = APIRouter()

@router.get("/health")
def health_check():
    return {"status": "ok", "message": "Forecasting API is running."}

@router.post("/train")
def train_models(background_tasks: BackgroundTasks):
    background_tasks.add_task(run_pipeline)
    return {"message": "Training pipeline started in the background."}

@router.post("/retrain")
def retrain_models(background_tasks: BackgroundTasks):
    # Same as train but logically could clear cache first
    background_tasks.add_task(run_pipeline)
    return {"message": "Retraining pipeline started in the background."}

@router.get("/forecast/{state}")
def get_forecast(state: str):
    try:
        forecast_data = generate_forecast(state)
        return {"state": state, "forecast": forecast_data}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/forecast-all")
def forecast_all():
    # To keep simple, we read dataset and iterate states
    from app.utils.data_processing import fetch_and_clean_data
    try:
        raw_df = fetch_and_clean_data()
        states = raw_df[settings.state_column].unique()
        
        all_forecasts = {}
        for state in states:
            all_forecasts[state] = generate_forecast(state)
            
        return all_forecasts
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/models")
def get_model_comparison():
    path = os.path.join(settings.reports_path, "model_comparison.csv")
    if not os.path.exists(path):
        return {"message": "No models trained yet. Please call /train first."}
    
    df = pd.read_csv(path)
    return df.to_dict(orient="records")
