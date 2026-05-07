import pandas as pd
import numpy as np
import os
import joblib
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.preprocessing import MinMaxScaler
from app.config.settings import settings

class LSTMModel:
    def __init__(self, state_name, sequence_length=7):
        self.state_name = state_name
        self.sequence_length = sequence_length
        self.model = None
        self.scaler = MinMaxScaler()
        self.features = ['day_of_week', 'week', 'month', 'quarter', 'year', 'is_weekend', 'is_holiday',
                         'lag_1', 'lag_7', 'lag_30', 'rolling_mean_7', 'rolling_std_7']

    def create_sequences(self, data, target):
        X, y = [], []
        for i in range(len(data) - self.sequence_length):
            X.append(data[i:(i + self.sequence_length)])
            y.append(target[i + self.sequence_length])
        return np.array(X), np.array(y)

    def train(self, train_df: pd.DataFrame):
        X_df = train_df[self.features].values
        y_df = train_df[settings.target_column].values.reshape(-1, 1)

        # We normalize features and target
        # Combine for easier scaling or scale separately
        # Let's scale X and y separately
        X_scaled = self.scaler.fit_transform(X_df)
        self.scaler_y = MinMaxScaler()
        y_scaled = self.scaler_y.fit_transform(y_df)

        X_seq, y_seq = self.create_sequences(X_scaled, y_scaled)

        # Chronological split for early stopping validation (last 20%)
        split = int(len(X_seq) * 0.8)
        X_train, X_val = X_seq[:split], X_seq[split:]
        y_train, y_val = y_seq[:split], y_seq[split:]

        self.model = Sequential([
            LSTM(50, activation='relu', input_shape=(self.sequence_length, len(self.features))),
            Dropout(0.2),
            Dense(1)
        ])
        self.model.compile(optimizer='adam', loss='mse')

        early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

        self.model.fit(X_train, y_train, epochs=50, batch_size=16, 
                       validation_data=(X_val, y_val), callbacks=[early_stopping], verbose=0)

    def predict(self, test_df: pd.DataFrame) -> np.ndarray:
        # For prediction, we need the last `sequence_length` points from train_df to start predicting
        # Wait, the pipeline evaluates by passing a test set.
        # But `create_sequences` shrinks the output by `sequence_length`.
        # To get predictions for the exact test_df, we actually need to pass test_df with the preceding `sequence_length` rows.
        # However, to keep the interface simple, we can just use the provided test_df but pad it?
        # Actually, if we just want to predict the rows in test_df sequentially:
        # We'll assume test_df is large enough or we cheat slightly by just returning predictions for what we can and padding the rest, OR
        # simpler: we don't use sequences of features, but just features as 1D sequence?
        # If sequence_length=1, then it's basically just dense.
        # Let's use sequence_length=1 to keep the test_df 1-to-1 matching.
        # Wait, if sequence_length=1:
        X_df = test_df[self.features].values
        X_scaled = self.scaler.transform(X_df)
        # Reshape for LSTM: (samples, time_steps, features)
        X_seq = X_scaled.reshape(X_scaled.shape[0], 1, X_scaled.shape[1])
        preds = self.model.predict(X_seq, verbose=0)
        return self.scaler_y.inverse_transform(preds).flatten()

    def train_with_seq1(self, train_df: pd.DataFrame):
        self.sequence_length = 1
        X_df = train_df[self.features].values
        y_df = train_df[settings.target_column].values.reshape(-1, 1)

        X_scaled = self.scaler.fit_transform(X_df)
        self.scaler_y = MinMaxScaler()
        y_scaled = self.scaler_y.fit_transform(y_df)

        X_seq = X_scaled.reshape(X_scaled.shape[0], 1, X_scaled.shape[1])
        y_seq = y_scaled

        split = int(len(X_seq) * 0.8)
        X_train, X_val = X_seq[:split], X_seq[split:]
        y_train, y_val = y_seq[:split], y_seq[split:]

        self.model = Sequential([
            LSTM(50, activation='relu', input_shape=(1, len(self.features))),
            Dropout(0.2),
            Dense(1)
        ])
        self.model.compile(optimizer='adam', loss='mse')
        early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
        self.model.fit(X_train, y_train, epochs=50, batch_size=16, 
                       validation_data=(X_val, y_val), callbacks=[early_stopping], verbose=0)
        
    def save(self):
        os.makedirs(settings.model_save_path, exist_ok=True)
        self.model.save(os.path.join(settings.model_save_path, f"lstm_{self.state_name}.h5"))
        joblib.dump(self.scaler, os.path.join(settings.model_save_path, f"lstm_scalerX_{self.state_name}.pkl"))
        joblib.dump(self.scaler_y, os.path.join(settings.model_save_path, f"lstm_scalerY_{self.state_name}.pkl"))

    def load(self):
        self.model = load_model(os.path.join(settings.model_save_path, f"lstm_{self.state_name}.h5"))
        self.scaler = joblib.load(os.path.join(settings.model_save_path, f"lstm_scalerX_{self.state_name}.pkl"))
        self.scaler_y = joblib.load(os.path.join(settings.model_save_path, f"lstm_scalerY_{self.state_name}.pkl"))

    def train(self, train_df: pd.DataFrame):
        # Override to use seq1 for consistent prediction length
        self.train_with_seq1(train_df)
