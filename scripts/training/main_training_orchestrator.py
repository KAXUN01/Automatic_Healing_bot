"""
Main Training Orchestrator for Google Colab
This script coordinates the training of all AI bot components: anomaly detection, 
reinforcement learning, and explainability models.
"""

import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import json

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Import training modules
from anomaly_detection_training import AnomalyDetectionTrainer
from reinforcement_learning_training import RLTrainer
from explainability_training import ExplainabilityTrainer
from data_utils import DataLoader, DataPreprocessor, DataVisualizer

class TrainingOrchestrator:
    """
    Main orchestrator for training all AI bot components
    """
    
    def __init__(self, config=None):
        """
        Initialize the training orchestrator
        
        Args:
            config (dict): Configuration parameters
        """
        self.config = config or self._get_default_config()
        self.results = {}
        self.training_log = []
        
        # Create necessary directories
        self._setup_directories()
        
        # Initialize components
        self.data_loader = DataLoader()
        self.data_preprocessor = DataPreprocessor()
        self.data_visualizer = DataVisualizer()
        
        print("🚀 Autonomous AI Bot Training Orchestrator Initialized")
        print("="*70)
    
    def _get_default_config(self):
        """Get default configuration parameters"""
        return {
            'data': {
                'n_samples': 100000,
                'anomaly_ratio': 0.15,
                'n_servers': 10,
                'sequence_length': 60
            },
            'anomaly_detection': {
                'train_lstm': True,
                'train_autoencoder': True,
                'train_random_forest': True,
                'epochs': 100,
                'batch_size': 32
            },
            'reinforcement_learning': {
                'episodes': 1000,
                'max_steps': 1000,
                'learning_rate': 0.001,
                'gamma': 0.95,
                'epsilon_decay': 0.995
            },
            'explainability': {
                'n_samples': 5000,
                'train_rf': True,
                'train_nn': True,
                'setup_lime': True,
                'setup_shap': True
            },
            'output': {
                'save_models': True,
                'save_plots': True,
                'save_reports': True,
                'models_dir': './models/',
                'plots_dir': './plots/',
                'reports_dir': './reports/'
            }
        }
    
    def _setup_directories(self):
        """Create necessary directories"""
        directories = [
            self.config['output']['models_dir'],
            self.config['output']['plots_dir'],
            self.config['output']['reports_dir'],
            './data/',
            './logs/'
        ]
        
        for directory in directories:
            os.makedirs(directory, exist_ok=True)
    
    def log_training_step(self, step, message, duration=None):
        """Log training step with timestamp"""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_entry = {
            'timestamp': timestamp,
            'step': step,
            'message': message,
            'duration': duration
        }
        self.training_log.append(log_entry)
        print(f"[{timestamp}] {step}: {message}")
        if duration:
            print(f"  Duration: {duration:.2f} seconds")
    
    def prepare_data(self):
        """Prepare and preprocess training data"""
        print("\n📊 PHASE 1: DATA PREPARATION")
        print("="*50)
        
        start_time = time.time()
        
        # Generate synthetic datasets
        self.log_training_step("DATA_01", "Generating synthetic server monitoring data...")
        
        # Main dataset for anomaly detection
        main_dataset_path = self.data_loader.download_synthetic_dataset(
            n_samples=self.config['data']['n_samples'],
            anomaly_ratio=self.config['data']['anomaly_ratio']
        )
        self.results['main_dataset_path'] = main_dataset_path
        
        # Multi-server dataset for RL training
        self.log_training_step("DATA_02", "Creating multi-server dataset...")
        multi_server_df = self.data_loader.create_server_metrics_dataset(
            n_servers=self.config['data']['n_servers'],
            n_samples=self.config['data']['n_samples'] // self.config['data']['n_servers']
        )
        self.results['multi_server_dataset'] = multi_server_df
        
        # Load and preprocess data
        self.log_training_step("DATA_03", "Loading and preprocessing data...")
        df = pd.read_csv(main_dataset_path)
        
        # Preprocess features
        feature_columns = [col for col in df.columns if col not in ['timestamp', 'anomaly']]
        df_processed = self.data_preprocessor.preprocess_features(df, feature_columns)
        
        # Create additional features
        df_rolling = self.data_preprocessor.create_rolling_features(df_processed, feature_columns[:5])
        df_lag = self.data_preprocessor.create_lag_features(df_processed, feature_columns[:5])
        
        # Handle missing values
        df_clean = self.data_preprocessor.handle_missing_values(df_rolling)
        
        self.results['processed_data'] = df_clean
        self.results['feature_columns'] = feature_columns
        
        duration = time.time() - start_time
        self.log_training_step("DATA_COMPLETE", "Data preparation completed", duration)
        
        return df_clean, feature_columns
    
    def train_anomaly_detection(self, df, feature_columns):
        """Train anomaly detection models"""
        print("\n🔍 PHASE 2: ANOMALY DETECTION TRAINING")
        print("="*50)
        
        start_time = time.time()
        
        # Initialize trainer
        trainer = AnomalyDetectionTrainer(
            sequence_length=self.config['data']['sequence_length'],
            features=len(feature_columns)
        )
        
        # Prepare data for training
        X = df[feature_columns].values
        y = df['anomaly'].values
        
        # Split data
        from sklearn.model_selection import train_test_split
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
        
        self.log_training_step("AD_01", f"Training data shape: {X_train_scaled.shape}")
        self.log_training_step("AD_02", f"Validation data shape: {X_val_scaled.shape}")
        self.log_training_step("AD_03", f"Test data shape: {X_test_scaled.shape}")
        
        # Train models
        if self.config['anomaly_detection']['train_lstm']:
            self.log_training_step("AD_04", "Training LSTM model...")
            lstm_model, lstm_history = trainer.train_lstm_model(
                X_train_scaled, y_train, X_val_scaled, y_val
            )
            self.results['lstm_model'] = lstm_model
            self.results['lstm_history'] = lstm_history
        
        if self.config['anomaly_detection']['train_autoencoder']:
            self.log_training_step("AD_05", "Training Autoencoder model...")
            autoencoder_model, autoencoder_history = trainer.train_autoencoder(
                X_train_scaled, X_val_scaled
            )
            self.results['autoencoder_model'] = autoencoder_model
            self.results['autoencoder_history'] = autoencoder_history
        
        if self.config['anomaly_detection']['train_random_forest']:
            self.log_training_step("AD_06", "Training Random Forest model...")
            rf_model = trainer.train_random_forest(X_train_scaled, y_train)
            self.results['rf_model'] = rf_model
        
        # Evaluate models
        self.log_training_step("AD_07", "Evaluating anomaly detection models...")
        trainer.evaluate_models(X_test_scaled, y_test)
        
        # Save models
        if self.config['output']['save_models']:
            trainer.save_models(self.config['output']['models_dir'])
        
        duration = time.time() - start_time
        self.log_training_step("AD_COMPLETE", "Anomaly detection training completed", duration)
        
        return trainer
    
    def train_reinforcement_learning(self):
        """Train reinforcement learning models"""
        print("\n🤖 PHASE 3: REINFORCEMENT LEARNING TRAINING")
        print("="*50)
        
        start_time = time.time()
        
        # Initialize RL trainer
        trainer = RLTrainer(
            episodes=self.config['reinforcement_learning']['episodes'],
            max_steps=self.config['reinforcement_learning']['max_steps']
        )
        
        # Train the agent
        self.log_training_step("RL_01", "Starting RL training...")
        scores, avg_scores = trainer.train()
        
        # Plot training progress
        if self.config['output']['save_plots']:
            trainer.plot_training_progress()
            plt.savefig(f"{self.config['output']['plots_dir']}rl_training_progress.png", 
                       dpi=300, bbox_inches='tight')
            plt.close()
        
        # Evaluate the trained agent
        self.log_training_step("RL_02", "Evaluating trained RL agent...")
        evaluation_scores, health_improvements, action_usage = trainer.evaluate_agent(num_episodes=20)
        
        # Store results
        self.results['rl_scores'] = scores
        self.results['rl_avg_scores'] = avg_scores
        self.results['rl_evaluation_scores'] = evaluation_scores
        self.results['rl_health_improvements'] = health_improvements
        self.results['rl_action_usage'] = action_usage
        
        # Save model
        if self.config['output']['save_models']:
            trainer.save_model(self.config['output']['models_dir'])
        
        duration = time.time() - start_time
        self.log_training_step("RL_COMPLETE", "Reinforcement learning training completed", duration)
        
        return trainer
    
    def train_explainability(self, df, feature_columns):
        """Train explainability models"""
        print("\n🧠 PHASE 4: EXPLAINABILITY TRAINING")
        print("="*50)
        
        start_time = time.time()
        
        # Initialize explainability trainer
        trainer = ExplainabilityTrainer()
        
        # Create explainable dataset
        self.log_training_step("EXP_01", "Creating explainable dataset...")
        X, y, ground_truth_explanations = trainer.create_explainable_dataset(
            n_samples=self.config['explainability']['n_samples']
        )
        
        # Train explainable models
        self.log_training_step("EXP_02", "Training explainable models...")
        rf_model, nn_model, X_test, y_test = trainer.train_explainable_model(X, y)
        
        # Setup explainers
        self.log_training_step("EXP_03", "Setting up explainers...")
        X_train, _, _, _ = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        X_train_scaled = trainer.scaler.fit_transform(X_train)
        
        if self.config['explainability']['setup_lime']:
            trainer.setup_lime_explainer(X_train_scaled, rf_model)
        
        if self.config['explainability']['setup_shap']:
            trainer.setup_shap_explainer(rf_model, X_train_scaled)
        
        # Generate explanations
        self.log_training_step("EXP_04", "Generating explanations...")
        explanations = trainer.generate_explanations(X_test, rf_model, sample_indices=range(10))
        
        # Visualize explanations
        if self.config['output']['save_plots']:
            for i in range(min(3, len(explanations))):
                trainer.visualize_explanations(explanations, X_test, sample_idx=i)
                plt.savefig(f"{self.config['output']['plots_dir']}explanation_sample_{i}.png", 
                           dpi=300, bbox_inches='tight')
                plt.close()
        
        # Create explanation report
        trainer.create_explanation_report(explanations, X_test, y_test)
        
        # Store results
        self.results['explanations'] = explanations
        self.results['ground_truth_explanations'] = ground_truth_explanations
        
        # Save models
        if self.config['output']['save_models']:
            trainer.save_explanation_models(self.config['output']['models_dir'])
        
        duration = time.time() - start_time
        self.log_training_step("EXP_COMPLETE", "Explainability training completed", duration)
        
        return trainer
    
    def create_training_report(self):
        """Create comprehensive training report"""
        print("\n📋 PHASE 5: GENERATING TRAINING REPORT")
        print("="*50)
        
        start_time = time.time()
        
        # Create training summary
        report = {
            'training_summary': {
                'start_time': self.training_log[0]['timestamp'] if self.training_log else None,
                'end_time': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                'total_steps': len(self.training_log),
                'config': self.config
            },
            'data_statistics': {
                'main_dataset_samples': self.config['data']['n_samples'],
                'anomaly_ratio': self.config['data']['anomaly_ratio'],
                'n_servers': self.config['data']['n_servers']
            },
            'model_performance': {},
            'training_log': self.training_log
        }
        
        # Add model performance metrics
        if 'rl_scores' in self.results:
            report['model_performance']['rl'] = {
                'final_score': self.results['rl_scores'][-1] if self.results['rl_scores'] else None,
                'avg_score': np.mean(self.results['rl_scores']) if self.results['rl_scores'] else None,
                'max_score': np.max(self.results['rl_scores']) if self.results['rl_scores'] else None
            }
        
        if 'rl_evaluation_scores' in self.results:
            report['model_performance']['rl_evaluation'] = {
                'avg_score': np.mean(self.results['rl_evaluation_scores']),
                'std_score': np.std(self.results['rl_evaluation_scores']),
                'avg_health_improvement': np.mean(self.results['rl_health_improvements']),
                'std_health_improvement': np.std(self.results['rl_health_improvements'])
            }
        
        # Save report
        if self.config['output']['save_reports']:
            report_path = f"{self.config['output']['reports_dir']}training_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            with open(report_path, 'w') as f:
                json.dump(report, f, indent=2, default=str)
            
            self.log_training_step("REPORT_01", f"Training report saved to {report_path}")
        
        # Create visualization summary
        self._create_training_summary_plots()
        
        duration = time.time() - start_time
        self.log_training_step("REPORT_COMPLETE", "Training report generated", duration)
        
        return report
    
    def _create_training_summary_plots(self):
        """Create summary plots of training results"""
        if not self.config['output']['save_plots']:
            return
        
        # Create training progress summary
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # RL Training Progress
        if 'rl_scores' in self.results and self.results['rl_scores']:
            axes[0, 0].plot(self.results['rl_scores'], alpha=0.3, label='Episode Scores')
            if 'rl_avg_scores' in self.results and self.results['rl_avg_scores']:
                axes[0, 0].plot(self.results['rl_avg_scores'], label='Average Score')
            axes[0, 0].set_title('RL Training Progress')
            axes[0, 0].set_xlabel('Episode')
            axes[0, 0].set_ylabel('Score')
            axes[0, 0].legend()
            axes[0, 0].grid(True, alpha=0.3)
        
        # RL Evaluation Results
        if 'rl_evaluation_scores' in self.results:
            axes[0, 1].hist(self.results['rl_evaluation_scores'], bins=20, alpha=0.7, label='Evaluation Scores')
            axes[0, 1].set_title('RL Evaluation Score Distribution')
            axes[0, 1].set_xlabel('Score')
            axes[0, 1].set_ylabel('Frequency')
            axes[0, 1].legend()
            axes[0, 1].grid(True, alpha=0.3)
        
        # Health Improvement Distribution
        if 'rl_health_improvements' in self.results:
            axes[1, 0].hist(self.results['rl_health_improvements'], bins=20, alpha=0.7, 
                           color='green', label='Health Improvements')
            axes[1, 0].set_title('Health Improvement Distribution')
            axes[1, 0].set_xlabel('Health Improvement')
            axes[1, 0].set_ylabel('Frequency')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)
        
        # Action Usage
        if 'rl_action_usage' in self.results:
            action_names = ['No Action', 'Restart Service', 'Scale Up', 'Scale Down', 
                           'Clear Cache', 'Restart Server', 'Load Balance']
            actions = list(self.results['rl_action_usage'].keys())
            counts = list(self.results['rl_action_usage'].values())
            
            axes[1, 1].bar(range(len(actions)), counts)
            axes[1, 1].set_title('Action Usage Distribution')
            axes[1, 1].set_xlabel('Action')
            axes[1, 1].set_ylabel('Count')
            axes[1, 1].set_xticks(range(len(actions)))
            axes[1, 1].set_xticklabels([action_names[i] for i in actions], rotation=45)
            axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f"{self.config['output']['plots_dir']}training_summary.png", 
                   dpi=300, bbox_inches='tight')
        plt.close()
    
    def run_full_training(self):
        """Run complete training pipeline"""
        print("🚀 STARTING COMPLETE AI BOT TRAINING PIPELINE")
        print("="*70)
        
        overall_start_time = time.time()
        
        try:
            # Phase 1: Data Preparation
            df, feature_columns = self.prepare_data()
            
            # Phase 2: Anomaly Detection Training
            anomaly_trainer = self.train_anomaly_detection(df, feature_columns)
            
            # Phase 3: Reinforcement Learning Training
            rl_trainer = self.train_reinforcement_learning()
            
            # Phase 4: Explainability Training
            explainability_trainer = self.train_explainability(df, feature_columns)
            
            # Phase 5: Generate Report
            report = self.create_training_report()
            
            # Final summary
            overall_duration = time.time() - overall_start_time
            self.log_training_step("TRAINING_COMPLETE", 
                                 "All training phases completed successfully!", 
                                 overall_duration)
            
            print("\n✅ TRAINING PIPELINE COMPLETED SUCCESSFULLY!")
            print("="*70)
            print(f"Total training time: {overall_duration:.2f} seconds")
            print(f"Models saved to: {self.config['output']['models_dir']}")
            print(f"Plots saved to: {self.config['output']['plots_dir']}")
            print(f"Reports saved to: {self.config['output']['reports_dir']}")
            
            return {
                'success': True,
                'anomaly_trainer': anomaly_trainer,
                'rl_trainer': rl_trainer,
                'explainability_trainer': explainability_trainer,
                'report': report,
                'duration': overall_duration
            }
            
        except Exception as e:
            self.log_training_step("TRAINING_ERROR", f"Training failed: {str(e)}")
            print(f"\n❌ TRAINING FAILED: {str(e)}")
            return {
                'success': False,
                'error': str(e),
                'duration': time.time() - overall_start_time
            }

def main():
    """
    Main function for Google Colab execution
    """
    print("🤖 Autonomous AI Bot - Complete Training Pipeline")
    print("="*70)
    print("This script will train all components of the AI bot:")
    print("• Anomaly Detection Models (LSTM, Autoencoder, Random Forest)")
    print("• Reinforcement Learning Agent (DQN)")
    print("• Explainability Models (LIME, SHAP)")
    print("="*70)
    
    # Initialize orchestrator
    orchestrator = TrainingOrchestrator()
    
    # Run complete training pipeline
    results = orchestrator.run_full_training()
    
    if results['success']:
        print("\n🎉 Training completed successfully!")
        print("Your AI bot is now ready for deployment!")
        
        # Display key metrics
        if 'rl_evaluation_scores' in results:
            avg_score = np.mean(results['rl_evaluation_scores'])
            print(f"RL Agent Average Score: {avg_score:.2f}")
        
        if 'rl_health_improvements' in results:
            avg_health_improvement = np.mean(results['rl_health_improvements'])
            print(f"Average Health Improvement: {avg_health_improvement:.2f}")
        
    else:
        print(f"\n❌ Training failed: {results['error']}")
        print("Please check the error message and try again.")

if __name__ == "__main__":
    main()
