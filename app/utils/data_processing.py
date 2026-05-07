import os
import urllib.request
import pandas as pd
import numpy as np
from app.config.settings import settings

def fetch_and_clean_data(url: str = "https://docs.google.com/spreadsheets/d/1I1sFHSOZa9tdQfCahF1W71L4hPrJxkf1/export?format=csv") -> pd.DataFrame:
    """
    Fetches data from Google Sheets, cleans the numeric columns,
    and handles missing dates/values.
    """
    local_data_path = os.path.join(settings.data_path, "dataset.csv")
    
    # Download if not exists
    if not os.path.exists(local_data_path):
        print("Downloading dataset...")
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req) as response:
            with open(local_data_path, 'wb') as f:
                f.write(response.read())
    
    # Load dataset
    df = pd.read_csv(local_data_path)
    
    # Clean Total column (e.g., "  109,574,036 " -> 109574036.0)
    df[settings.target_column] = df[settings.target_column].astype(str).str.replace(',', '').str.strip()
    df[settings.target_column] = pd.to_numeric(df[settings.target_column], errors='coerce')
    
    # Convert Date column to datetime
    df[settings.date_column] = pd.to_datetime(df[settings.date_column], format='mixed', dayfirst=True)
    
    # Aggregate Total by State and Date (since there's a Category column)
    df = df.groupby([settings.state_column, settings.date_column])[settings.target_column].sum().reset_index()
    
    # Ensure sequential dates and handle missing values per state
    clean_dfs = []
    states = df[settings.state_column].unique()
    for state in states:
        state_df = df[df[settings.state_column] == state].copy()
        state_df = state_df.set_index(settings.date_column).sort_index()
        
        # Resample to daily
        state_df = state_df.resample('D').sum()
        
        # Fill missing values
        state_df[settings.target_column] = state_df[settings.target_column].replace(0, np.nan)
        state_df[settings.target_column] = state_df[settings.target_column].interpolate(method='linear')
        state_df[settings.target_column] = state_df[settings.target_column].ffill().bfill()
        
        state_df = state_df.reset_index()
        state_df[settings.state_column] = state
        clean_dfs.append(state_df)
        
    final_df = pd.concat(clean_dfs, ignore_index=True)
    return final_df
