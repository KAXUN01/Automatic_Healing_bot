"""
Anomaly Detection Model Training Script for Google Colab
This script trains LSTM, Autoencoder, and Random Forest models for server health anomaly detection.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input, RepeatVector, TimeDistributed
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import warnings
warnings.filterwarnings('ignore')

class AnomalyDetectionTrainer:
    def __init__(self, sequence_length=60, features=10):
        """
        Initialize the anomaly detection trainer
        
        Args:
            sequence_length (int): Length of time sequences for LSTM
            features (int): Number of input features
        """
        self.sequence_length = sequence_length
        self.features = features
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.models = {}
        
    def create_synthetic_data(self, n_samples=10000, anomaly_ratio=0.1):
        """
        Create synthetic server monitoring data for training
        
        Args:
            n_samples (int): Number of samples to generate
            anomaly_ratio (float): Ratio of anomalous samples
            
        Returns:
            tuple: (X, y) features and labels
        """
        print("Generating synthetic server monitoring data...")
        
        # Generate normal server metrics
        np.random.seed(42)
        n_normal = int(n_samples * (1 - anomaly_ratio))
        n_anomaly = n_samples - n_normal
        
        # Normal server behavior
        normal_data = []
        for i in range(n_normal):
            # CPU usage (0-100%)
            cpu = np.random.normal(45, 15)
            cpu = np.clip(cpu, 0, 100)
            
            # Memory usage (0-100%)
            memory = np.random.normal(60, 20)
            memory = np.clip(memory, 0, 100)
            
            # Disk usage (0-100%)
            disk = np.random.normal(40, 10)
            disk = np.clip(disk, 0, 100)
            
            # Network I/O (0-1000 MB/s)
            network_in = np.random.exponential(50)
            network_out = np.random.exponential(30)
            
            # Response time (0-5000 ms)
            response_time = np.random.exponential(200)
            
            # Active connections
            connections = np.random.poisson(50)
            
            # Error rate (0-1)
            error_rate = np.random.beta(2, 98)
            
            # Load average
            load_avg = np.random.gamma(2, 0.5)
            
            # Temperature (30-80°C)
            temperature = np.random.normal(55, 10)
            temperature = np.clip(temperature, 30, 80)
            
            normal_data.append([
                cpu, memory, disk, network_in, network_out,
                response_time, connections, error_rate, load_avg, temperature
            ])
        
        # Anomalous server behavior
        anomaly_data = []
        for i in range(n_anomaly):
            # High CPU usage
            cpu = np.random.normal(85, 10)
            cpu = np.clip(cpu, 70, 100)
            
            # High memory usage
            memory = np.random.normal(90, 8)
            memory = np.clip(memory, 80, 100)
            
            # High disk usage
            disk = np.random.normal(85, 10)
            disk = np.clip(disk, 70, 100)
            
            # Unusual network patterns
            network_in = np.random.exponential(200)
            network_out = np.random.exponential(150)
            
            # High response time
            response_time = np.random.exponential(2000)
            
            # Too many connections
            connections = np.random.poisson(200)
            
            # High error rate
            error_rate = np.random.beta(20, 80)
            
            # High load average
            load_avg = np.random.gamma(5, 1)
            
            # High temperature
            temperature = np.random.normal(75, 5)
            temperature = np.clip(temperature, 70, 85)
            
            anomaly_data.append([
                cpu, memory, disk, network_in, network_out,
                response_time, connections, error_rate, load_avg, temperature
            ])
        
        # Combine data
        X = np.vstack([normal_data, anomaly_data])
        y = np.hstack([np.zeros(n_normal), np.ones(n_anomaly)])
        
        # Shuffle data
        indices = np.random.permutation(len(X))
        X = X[indices]
        y = y[indices]
        
        print(f"Generated {len(X)} samples with {np.sum(y)} anomalies ({np.sum(y)/len(y)*100:.1f}%)")
        return X, y
    
    def create_sequences(self, X, y):
        """
        Create sequences for LSTM training
        
        Args:
            X (array): Input features
            y (array): Labels
            
        Returns:
            tuple: (X_seq, y_seq) sequences and labels
        """
        X_seq, y_seq = [], []
        
        for i in range(len(X) - self.sequence_length + 1):
            X_seq.append(X[i:i + self.sequence_length])
            y_seq.append(y[i + self.sequence_length - 1])
        
        return np.array(X_seq), np.array(y_seq)
    
    def build_lstm_model(self, input_shape):
        """
        Build LSTM model for anomaly detection
        
        Args:
            input_shape (tuple): Input shape for the model
            
        Returns:
            Model: Compiled LSTM model
        """
        model = Sequential([
            LSTM(64, return_sequences=True, input_shape=input_shape),
            Dropout(0.2),
            LSTM(32, return_sequences=False),
            Dropout(0.2),
            Dense(16, activation='relu'),
            Dense(1, activation='sigmoid')
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def build_autoencoder(self, input_shape):
        """
        Build autoencoder model for anomaly detection
        
        Args:
            input_shape (tuple): Input shape for the model
            
        Returns:
            Model: Compiled autoencoder model
        """
        # Encoder
        input_layer = Input(shape=input_shape)
        encoder = Dense(64, activation='relu')(input_layer)
        encoder = Dense(32, activation='relu')(encoder)
        encoder = Dense(16, activation='relu')(encoder)
        
        # Decoder
        decoder = Dense(32, activation='relu')(encoder)
        decoder = Dense(64, activation='relu')(decoder)
        decoder = Dense(input_shape[0], activation='sigmoid')(decoder)
        
        autoencoder = Model(input_layer, decoder)
        autoencoder.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='mse'
        )
        
        return autoencoder
    
    def train_lstm_model(self, X_train, y_train, X_val, y_val):
        """
        Train LSTM model
        
        Args:
            X_train, y_train: Training data
            X_val, y_val: Validation data
            
        Returns:
            Model: Trained LSTM model
        """
        print("Training LSTM model...")
        
        # Create sequences
        X_train_seq, y_train_seq = self.create_sequences(X_train, y_train)
        X_val_seq, y_val_seq = self.create_sequences(X_val, y_val)
        
        # Build model
        model = self.build_lstm_model((self.sequence_length, self.features))
        
        # Callbacks
        callbacks = [
            EarlyStopping(patience=10, restore_best_weights=True),
            ReduceLROnPlateau(factor=0.5, patience=5)
        ]
        
        # Train model
        history = model.fit(
            X_train_seq, y_train_seq,
            validation_data=(X_val_seq, y_val_seq),
            epochs=100,
            batch_size=32,
            callbacks=callbacks,
            verbose=1
        )
        
        self.models['lstm'] = model
        return model, history
    
    def train_autoencoder(self, X_train, X_val):
        """
        Train autoencoder model
        
        Args:
            X_train, X_val: Training and validation data
            
        Returns:
            Model: Trained autoencoder model
        """
        print("Training Autoencoder model...")
        
        # Build model
        model = self.build_autoencoder((self.features,))
        
        # Callbacks
        callbacks = [
            EarlyStopping(patience=10, restore_best_weights=True),
            ReduceLROnPlateau(factor=0.5, patience=5)
        ]
        
        # Train model
        history = model.fit(
            X_train, X_train,  # Autoencoder learns to reconstruct input
            validation_data=(X_val, X_val),
            epochs=100,
            batch_size=32,
            callbacks=callbacks,
            verbose=1
        )
        
        self.models['autoencoder'] = model
        return model, history
    
    def train_random_forest(self, X_train, y_train):
        """
        Train Random Forest model
        
        Args:
            X_train, y_train: Training data
            
        Returns:
            Model: Trained Random Forest model
        """
        print("Training Random Forest model...")
        
        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            n_jobs=-1
        )
        
        model.fit(X_train, y_train)
        self.models['random_forest'] = model
        return model
    
    def evaluate_models(self, X_test, y_test):
        """
        Evaluate all trained models
        
        Args:
            X_test, y_test: Test data
        """
        print("\n" + "="*50)
        print("MODEL EVALUATION RESULTS")
        print("="*50)
        
        # LSTM Evaluation
        if 'lstm' in self.models:
            print("\nLSTM Model Results:")
            X_test_seq, y_test_seq = self.create_sequences(X_test, y_test)
            lstm_pred = self.models['lstm'].predict(X_test_seq)
            lstm_pred_binary = (lstm_pred > 0.5).astype(int).flatten()
            
            print(f"Accuracy: {np.mean(lstm_pred_binary == y_test_seq):.4f}")
            print(f"AUC Score: {roc_auc_score(y_test_seq, lstm_pred):.4f}")
            print("\nClassification Report:")
            print(classification_report(y_test_seq, lstm_pred_binary))
        
        # Autoencoder Evaluation
        if 'autoencoder' in self.models:
            print("\nAutoencoder Model Results:")
            reconstruction_error = np.mean(np.square(X_test - self.models['autoencoder'].predict(X_test)), axis=1)
            threshold = np.percentile(reconstruction_error, 90)  # Use 90th percentile as threshold
            autoencoder_pred = (reconstruction_error > threshold).astype(int)
            
            print(f"Accuracy: {np.mean(autoencoder_pred == y_test):.4f}")
            print(f"AUC Score: {roc_auc_score(y_test, reconstruction_error):.4f}")
            print("\nClassification Report:")
            print(classification_report(y_test, autoencoder_pred))
        
        # Random Forest Evaluation
        if 'random_forest' in self.models:
            print("\nRandom Forest Model Results:")
            rf_pred = self.models['random_forest'].predict(X_test)
            rf_pred_proba = self.models['random_forest'].predict_proba(X_test)[:, 1]
            
            print(f"Accuracy: {np.mean(rf_pred == y_test):.4f}")
            print(f"AUC Score: {roc_auc_score(y_test, rf_pred_proba):.4f}")
            print("\nClassification Report:")
            print(classification_report(y_test, rf_pred))
    
    def plot_training_history(self, history, model_name):
        """
        Plot training history
        
        Args:
            history: Training history object
            model_name (str): Name of the model
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        # Plot accuracy
        ax1.plot(history.history['loss'], label='Training Loss')
        ax1.plot(history.history['val_loss'], label='Validation Loss')
        ax1.set_title(f'{model_name} - Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        
        # Plot loss
        if 'accuracy' in history.history:
            ax2.plot(history.history['accuracy'], label='Training Accuracy')
            ax2.plot(history.history['val_accuracy'], label='Validation Accuracy')
            ax2.set_title(f'{model_name} - Accuracy')
            ax2.set_xlabel('Epoch')
            ax2.set_ylabel('Accuracy')
            ax2.legend()
        
        plt.tight_layout()
        plt.show()
    
    def save_models(self, save_path='./models/'):
        """
        Save trained models
        
        Args:
            save_path (str): Path to save models
        """
        import os
        os.makedirs(save_path, exist_ok=True)
        
        for model_name, model in self.models.items():
            if model_name in ['lstm', 'autoencoder']:
                model.save(f"{save_path}{model_name}_model.h5")
            else:
                import joblib
                joblib.dump(model, f"{save_path}{model_name}_model.pkl")
        
        print(f"Models saved to {save_path}")

def main():
    """
    Main training function for Google Colab
    """
    print("🚀 Starting Anomaly Detection Model Training")
    print("="*60)
    
    # Initialize trainer
    trainer = AnomalyDetectionTrainer(sequence_length=60, features=10)
    
    # Generate synthetic data
    X, y = trainer.create_synthetic_data(n_samples=10000, anomaly_ratio=0.15)
    
    # Split data
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )
    
    # Scale features
    X_train_scaled = trainer.scaler.fit_transform(X_train)
    X_val_scaled = trainer.scaler.transform(X_val)
    X_test_scaled = trainer.scaler.transform(X_test)
    
    print(f"Training set: {X_train_scaled.shape}")
    print(f"Validation set: {X_val_scaled.shape}")
    print(f"Test set: {X_test_scaled.shape}")
    
    # Train models
    print("\n" + "="*50)
    print("TRAINING MODELS")
    print("="*50)
    
    # Train LSTM
    lstm_model, lstm_history = trainer.train_lstm_model(
        X_train_scaled, y_train, X_val_scaled, y_val
    )
    trainer.plot_training_history(lstm_history, "LSTM")
    
    # Train Autoencoder
    autoencoder_model, autoencoder_history = trainer.train_autoencoder(
        X_train_scaled, X_val_scaled
    )
    trainer.plot_training_history(autoencoder_history, "Autoencoder")
    
    # Train Random Forest
    rf_model = trainer.train_random_forest(X_train_scaled, y_train)
    
    # Evaluate models
    trainer.evaluate_models(X_test_scaled, y_test)
    
    # Save models
    trainer.save_models()
    
    print("\n✅ Training completed successfully!")
    print("Models are ready for deployment in the self-healing system.")

if __name__ == "__main__":
    main()
