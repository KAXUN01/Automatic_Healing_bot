"""
Explainability Model Training Script for Google Colab
This script trains models for explaining AI decisions in server health management.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Dense, Input, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import lime
import lime.lime_tabular
import shap
import warnings
warnings.filterwarnings('ignore')

class ExplainabilityTrainer:
    """
    Trainer for explainable AI models in server health management
    """
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.explainer = None
        self.shap_explainer = None
        self.feature_names = [
            'CPU_Usage', 'Memory_Usage', 'Disk_Usage', 'Network_In', 'Network_Out',
            'Response_Time', 'Connections', 'Error_Rate', 'Load_Average', 'Temperature'
        ]
        
    def create_explainable_dataset(self, n_samples=5000):
        """
        Create dataset with clear feature relationships for explainability
        
        Args:
            n_samples (int): Number of samples to generate
            
        Returns:
            tuple: (X, y, explanations) features, labels, and ground truth explanations
        """
        print("Generating explainable dataset...")
        
        np.random.seed(42)
        X = []
        y = []
        explanations = []
        
        for i in range(n_samples):
            # Generate server metrics with clear relationships
            cpu = np.random.uniform(0, 100)
            memory = np.random.uniform(0, 100)
            disk = np.random.uniform(0, 100)
            network_in = np.random.exponential(50)
            network_out = np.random.exponential(30)
            response_time = np.random.exponential(200)
            connections = np.random.poisson(50)
            error_rate = np.random.beta(2, 98)
            load_avg = np.random.gamma(2, 0.5)
            temperature = np.random.normal(55, 10)
            
            # Create clear anomaly patterns
            is_anomaly = False
            explanation = []
            
            # High CPU anomaly
            if cpu > 85:
                is_anomaly = True
                explanation.append("High CPU usage")
                response_time *= 2  # High CPU affects response time
                temperature += 10  # High CPU increases temperature
            
            # High Memory anomaly
            if memory > 90:
                is_anomaly = True
                explanation.append("High memory usage")
                response_time *= 1.5  # Memory pressure affects response time
            
            # High Error Rate anomaly
            if error_rate > 0.1:
                is_anomaly = True
                explanation.append("High error rate")
                response_time *= 1.8  # Errors increase response time
            
            # High Temperature anomaly
            if temperature > 75:
                is_anomaly = True
                explanation.append("High temperature")
                cpu += 5  # High temperature affects CPU performance
            
            # High Response Time anomaly
            if response_time > 2000:
                is_anomaly = True
                explanation.append("High response time")
            
            # Multiple simultaneous issues
            if cpu > 70 and memory > 70:
                is_anomaly = True
                explanation.append("High CPU and memory usage")
            
            # Keep values within bounds
            cpu = np.clip(cpu, 0, 100)
            memory = np.clip(memory, 0, 100)
            disk = np.clip(disk, 0, 100)
            response_time = np.clip(response_time, 0, 5000)
            temperature = np.clip(temperature, 30, 85)
            
            X.append([cpu, memory, disk, network_in, network_out, 
                     response_time, connections, error_rate, load_avg, temperature])
            y.append(1 if is_anomaly else 0)
            explanations.append(explanation if is_anomaly else [])
        
        X = np.array(X)
        y = np.array(y)
        
        print(f"Generated {len(X)} samples with {np.sum(y)} anomalies ({np.sum(y)/len(y)*100:.1f}%)")
        return X, y, explanations
    
    def train_explainable_model(self, X, y):
        """
        Train a model optimized for explainability
        
        Args:
            X (array): Input features
            y (array): Labels
            
        Returns:
            Model: Trained explainable model
        """
        print("Training explainable model...")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train Random Forest (highly explainable)
        rf_model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            n_jobs=-1
        )
        rf_model.fit(X_train_scaled, y_train)
        
        # Train Neural Network for comparison
        nn_model = self._build_neural_network(X_train_scaled.shape[1])
        
        # Train neural network
        callbacks = [
            EarlyStopping(patience=10, restore_best_weights=True),
            ReduceLROnPlateau(factor=0.5, patience=5)
        ]
        
        nn_model.fit(
            X_train_scaled, y_train,
            validation_data=(X_test_scaled, y_test),
            epochs=100,
            batch_size=32,
            callbacks=callbacks,
            verbose=0
        )
        
        # Evaluate models
        rf_pred = rf_model.predict(X_test_scaled)
        nn_pred = (nn_model.predict(X_test_scaled) > 0.5).astype(int).flatten()
        
        print("\nRandom Forest Results:")
        print(classification_report(y_test, rf_pred))
        
        print("\nNeural Network Results:")
        print(classification_report(y_test, nn_pred))
        
        return rf_model, nn_model, X_test_scaled, y_test
    
    def _build_neural_network(self, input_dim):
        """Build neural network for explainability"""
        model = Sequential([
            Dense(64, activation='relu', input_shape=(input_dim,)),
            Dropout(0.3),
            Dense(32, activation='relu'),
            Dropout(0.3),
            Dense(16, activation='relu'),
            Dense(1, activation='sigmoid')
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def setup_lime_explainer(self, X_train, model):
        """
        Setup LIME explainer for model interpretability
        
        Args:
            X_train (array): Training data
            model: Trained model
        """
        print("Setting up LIME explainer...")
        
        def model_predict_proba(X):
            if hasattr(model, 'predict_proba'):
                return model.predict_proba(X)
            else:
                pred = model.predict(X)
                return np.column_stack([1-pred, pred])
        
        self.explainer = lime.lime_tabular.LimeTabularExplainer(
            X_train,
            feature_names=self.feature_names,
            class_names=['Normal', 'Anomaly'],
            mode='classification'
        )
        
        self.model_predict_proba = model_predict_proba
        print("LIME explainer ready!")
    
    def setup_shap_explainer(self, model, X_train):
        """
        Setup SHAP explainer for model interpretability
        
        Args:
            model: Trained model
            X_train (array): Training data
        """
        print("Setting up SHAP explainer...")
        
        if hasattr(model, 'predict_proba'):
            # For tree-based models
            self.shap_explainer = shap.TreeExplainer(model)
        else:
            # For neural networks
            def model_predict(X):
                return model.predict(X)
            
            # Use a subset of training data as background
            background = X_train[:100]
            self.shap_explainer = shap.Explainer(model_predict, background)
        
        print("SHAP explainer ready!")
    
    def generate_explanations(self, X_test, model, sample_indices=None):
        """
        Generate explanations for test samples
        
        Args:
            X_test (array): Test data
            model: Trained model
            sample_indices (list): Indices of samples to explain
            
        Returns:
            dict: Explanations for each sample
        """
        if sample_indices is None:
            sample_indices = range(min(10, len(X_test)))
        
        explanations = {}
        
        for idx in sample_indices:
            sample = X_test[idx:idx+1]
            prediction = model.predict(sample)[0]
            
            # LIME explanation
            if self.explainer is not None:
                lime_exp = self.explainer.explain_instance(
                    sample[0], 
                    self.model_predict_proba,
                    num_features=len(self.feature_names)
                )
                lime_explanation = dict(lime_exp.as_list())
            else:
                lime_explanation = {}
            
            # SHAP explanation
            if self.shap_explainer is not None:
                shap_values = self.shap_explainer(sample)
                if hasattr(shap_values, 'values'):
                    shap_explanation = dict(zip(
                        self.feature_names, 
                        shap_values.values[0]
                    ))
                else:
                    shap_explanation = dict(zip(
                        self.feature_names, 
                        shap_values[0]
                    ))
            else:
                shap_explanation = {}
            
            explanations[idx] = {
                'prediction': prediction,
                'lime': lime_explanation,
                'shap': shap_explanation
            }
        
        return explanations
    
    def visualize_explanations(self, explanations, X_test, sample_idx=0):
        """
        Visualize explanations for a sample
        
        Args:
            explanations (dict): Generated explanations
            X_test (array): Test data
            sample_idx (int): Index of sample to visualize
        """
        if sample_idx not in explanations:
            print(f"Sample {sample_idx} not found in explanations")
            return
        
        exp = explanations[sample_idx]
        sample = X_test[sample_idx]
        
        # Create visualization
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Feature values
        axes[0, 0].bar(self.feature_names, sample)
        axes[0, 0].set_title(f'Sample {sample_idx} - Feature Values')
        axes[0, 0].set_ylabel('Value')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # LIME explanation
        if exp['lime']:
            lime_features = list(exp['lime'].keys())
            lime_values = list(exp['lime'].values())
            axes[0, 1].bar(lime_features, lime_values)
            axes[0, 1].set_title('LIME Feature Importance')
            axes[0, 1].set_ylabel('Importance')
            axes[0, 1].tick_params(axis='x', rotation=45)
        
        # SHAP explanation
        if exp['shap']:
            shap_features = list(exp['shap'].keys())
            shap_values = list(exp['shap'].values())
            colors = ['red' if v < 0 else 'blue' for v in shap_values]
            axes[1, 0].bar(shap_features, shap_values, color=colors)
            axes[1, 0].set_title('SHAP Feature Importance')
            axes[1, 0].set_ylabel('SHAP Value')
            axes[1, 0].tick_params(axis='x', rotation=45)
            axes[1, 0].axhline(y=0, color='black', linestyle='-', alpha=0.3)
        
        # Prediction summary
        axes[1, 1].text(0.5, 0.7, f'Prediction: {exp["prediction"]:.3f}', 
                        ha='center', va='center', fontsize=14, 
                        bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue"))
        axes[1, 1].text(0.5, 0.5, f'Anomaly: {"Yes" if exp["prediction"] > 0.5 else "No"}', 
                        ha='center', va='center', fontsize=12)
        axes[1, 1].text(0.5, 0.3, f'Confidence: {abs(exp["prediction"] - 0.5) * 200:.1f}%', 
                        ha='center', va='center', fontsize=12)
        axes[1, 1].set_xlim(0, 1)
        axes[1, 1].set_ylim(0, 1)
        axes[1, 1].set_title('Prediction Summary')
        axes[1, 1].axis('off')
        
        plt.tight_layout()
        plt.show()
    
    def create_explanation_report(self, explanations, X_test, y_test):
        """
        Create a comprehensive explanation report
        
        Args:
            explanations (dict): Generated explanations
            X_test (array): Test data
            y_test (array): True labels
        """
        print("\n" + "="*60)
        print("EXPLAINABILITY REPORT")
        print("="*60)
        
        for idx, exp in explanations.items():
            sample = X_test[idx]
            true_label = y_test[idx]
            prediction = exp['prediction']
            
            print(f"\nSample {idx}:")
            print(f"True Label: {'Anomaly' if true_label else 'Normal'}")
            print(f"Prediction: {'Anomaly' if prediction > 0.5 else 'Normal'} ({prediction:.3f})")
            print(f"Correct: {'Yes' if (prediction > 0.5) == true_label else 'No'}")
            
            # Top contributing features (LIME)
            if exp['lime']:
                lime_sorted = sorted(exp['lime'].items(), key=lambda x: abs(x[1]), reverse=True)
                print(f"\nTop LIME Features:")
                for feature, importance in lime_sorted[:5]:
                    print(f"  {feature}: {importance:.3f}")
            
            # Top contributing features (SHAP)
            if exp['shap']:
                shap_sorted = sorted(exp['shap'].items(), key=lambda x: abs(x[1]), reverse=True)
                print(f"\nTop SHAP Features:")
                for feature, importance in shap_sorted[:5]:
                    print(f"  {feature}: {importance:.3f}")
            
            print("-" * 40)
    
    def save_explanation_models(self, save_path='./models/'):
        """
        Save explanation models and data
        
        Args:
            save_path (str): Path to save models
        """
        import os
        import pickle
        os.makedirs(save_path, exist_ok=True)
        
        # Save explainer objects
        if self.explainer is not None:
            with open(f"{save_path}lime_explainer.pkl", 'wb') as f:
                pickle.dump(self.explainer, f)
        
        if self.shap_explainer is not None:
            with open(f"{save_path}shap_explainer.pkl", 'wb') as f:
                pickle.dump(self.shap_explainer, f)
        
        print(f"Explanation models saved to {save_path}")

def main():
    """
    Main training function for Google Colab
    """
    print("🧠 Starting Explainability Model Training")
    print("="*60)
    
    # Initialize trainer
    trainer = ExplainabilityTrainer()
    
    # Create explainable dataset
    X, y, ground_truth_explanations = trainer.create_explainable_dataset(n_samples=5000)
    
    # Train explainable models
    rf_model, nn_model, X_test, y_test = trainer.train_explainable_model(X, y)
    
    # Setup explainers
    X_train, _, _, _ = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    X_train_scaled = trainer.scaler.fit_transform(X_train)
    
    trainer.setup_lime_explainer(X_train_scaled, rf_model)
    trainer.setup_shap_explainer(rf_model, X_train_scaled)
    
    # Generate explanations for test samples
    explanations = trainer.generate_explanations(X_test, rf_model, sample_indices=range(5))
    
    # Visualize explanations
    for i in range(min(3, len(explanations))):
        trainer.visualize_explanations(explanations, X_test, sample_idx=i)
    
    # Create explanation report
    trainer.create_explanation_report(explanations, X_test, y_test)
    
    # Save models
    trainer.save_explanation_models()
    
    print("\n✅ Explainability training completed successfully!")
    print("Models are ready to provide transparent AI decisions!")

if __name__ == "__main__":
    main()
