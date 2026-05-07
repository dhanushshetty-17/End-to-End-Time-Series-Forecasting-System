import pandas as pd
import numpy as np
import os
from app.config.settings import settings
from app.utils.data_processing import fetch_and_clean_data
from app.utils.feature_engineering import create_features
from app.utils.evaluation import evaluate_predictions
from app.models.arima_model import SARIMAModel
from app.models.prophet_model import ProphetModel
from app.models.xgboost_model import XGBoostModel
from app.models.lstm_model import LSTMModel

def split_data(df: pd.DataFrame, test_size=0.15):
    # Chronological split
    split_idx = int(len(df) * (1 - test_size))
    train = df.iloc[:split_idx]
    test = df.iloc[split_idx:]
    return train, test

def run_pipeline():
    print("Fetching and cleaning data...")
    raw_df = fetch_and_clean_data()
    print("Creating features...")
    df = create_features(raw_df)
    
    states = df[settings.state_column].unique()
    comparison_results = []
    
    for state in states:
        print(f"--- Training models for {state} ---")
        state_df = df[df[settings.state_column] == state].copy()
        train_df, test_df = split_data(state_df)
        
        y_true = test_df[settings.target_column].values
        
        models = {
            "SARIMA": SARIMAModel(state),
            "Prophet": ProphetModel(state),
            "XGBoost": XGBoostModel(state),
            "LSTM": LSTMModel(state)
        }
        
        state_metrics = []
        best_rmse = float('inf')
        best_model_name = None
        
        for name, model in models.items():
            print(f"Training {name}...")
            try:
                model.train(train_df)
                y_pred = model.predict(test_df)
                
                metrics = evaluate_predictions(y_true, y_pred)
                metrics['Model'] = name
                metrics['State'] = state
                state_metrics.append(metrics)
                
                # Save all models
                model.save()
                
                if metrics['RMSE'] < best_rmse:
                    best_rmse = metrics['RMSE']
                    best_model_name = name
            except Exception as e:
                print(f"Error training {name} for {state}: {e}")
                
        # Save best model name for this state
        with open(os.path.join(settings.model_save_path, f"best_model_{state}.txt"), "w") as f:
            f.write(best_model_name if best_model_name else "None")
            
        comparison_results.extend(state_metrics)
        print(f"Best model for {state} is {best_model_name}")
        
    # Save comparison report
    os.makedirs(settings.reports_path, exist_ok=True)
    comp_df = pd.DataFrame(comparison_results)
    comp_df.to_csv(os.path.join(settings.reports_path, "model_comparison.csv"), index=False)
    
    with open(os.path.join(settings.reports_path, "evaluation_report.txt"), "w") as f:
        f.write("Model Evaluation Report\n")
        f.write("========================\n")
        for state in states:
            state_res = comp_df[comp_df['State'] == state]
            f.write(f"\nState: {state}\n")
            f.write(state_res.to_string(index=False))
            f.write("\n")
            
    print("Training complete! Comparison saved.")
