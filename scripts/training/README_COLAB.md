# AI Bot Training - Google Colab Quick Start Guide

## 🚀 Quick Start

### Option 1: One-Click Setup (Recommended)
```python
# Run this cell in Google Colab
!git clone https://github.com/KAXUN01/Automatic_Healing_bot.git
%cd Automatic_Healing_bot
!python scripts/training/colab_setup.py
```

### Option 2: Manual Setup
```python
# 1. Install packages
!pip install -r scripts/training/requirements_colab.txt

# 2. Import and run training
import sys
sys.path.append('/content/Automatic_Healing_bot')

from scripts.training.main_training_orchestrator import TrainingOrchestrator
import warnings
warnings.filterwarnings('ignore')

# 3. Configure and run training
config = {
    'data': {
        'n_samples': 50000,  # Adjust based on your Colab resources
        'anomaly_ratio': 0.15,
        'n_servers': 5,
        'sequence_length': 60
    },
    'anomaly_detection': {
        'train_lstm': True,
        'train_autoencoder': True,
        'train_random_forest': True,
        'epochs': 50,
        'batch_size': 32
    },
    'reinforcement_learning': {
        'episodes': 500,
        'max_steps': 500,
        'learning_rate': 0.001,
        'gamma': 0.95,
        'epsilon_decay': 0.995
    },
    'explainability': {
        'n_samples': 2000,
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

# Run training
orchestrator = TrainingOrchestrator(config)
results = orchestrator.run_full_training()
```

## 📊 What Gets Trained

### 1. Anomaly Detection Models
- **LSTM**: Long Short-Term Memory network for time series anomaly detection
- **Autoencoder**: Deep learning model for reconstruction-based anomaly detection
- **Random Forest**: Ensemble method for feature-based anomaly detection

### 2. Reinforcement Learning Agent
- **DQN**: Deep Q-Network for autonomous server healing actions
- **Actions**: Restart service, scale up/down, clear cache, restart server, load balance
- **Environment**: Simulated server environment with realistic metrics

### 3. Explainability Models
- **LIME**: Local Interpretable Model-agnostic Explanations
- **SHAP**: SHapley Additive exPlanations
- **Feature Importance**: Understanding which metrics drive decisions

## 🎯 Training Components

### Data Generation
- **Synthetic Server Data**: 50,000+ samples with realistic server metrics
- **Multi-Server Environment**: 5+ servers with different characteristics
- **Anomaly Patterns**: CPU spikes, memory leaks, disk issues, network problems
- **Time Series**: 5-minute intervals over 30+ days

### Model Training
- **Anomaly Detection**: 3 different models for robust detection
- **RL Agent**: 500+ episodes of autonomous healing training
- **Explainability**: Transparent decision-making models

### Evaluation
- **Performance Metrics**: Accuracy, precision, recall, F1-score
- **RL Metrics**: Average score, health improvement, action usage
- **Explainability**: Feature importance, decision explanations

## 📈 Expected Results

### Anomaly Detection
- **Accuracy**: 85-95% on test data
- **Precision**: 80-90% for anomaly detection
- **Recall**: 75-85% for anomaly detection

### Reinforcement Learning
- **Average Score**: 50-100 points per episode
- **Health Improvement**: 10-30 points average improvement
- **Action Success Rate**: 70-85% successful healing actions

### Explainability
- **Feature Importance**: Clear ranking of important metrics
- **Decision Explanations**: Understandable reasoning for each decision
- **Model Transparency**: Full visibility into AI decision-making

## ⚙️ Configuration Options

### Data Configuration
```python
'data': {
    'n_samples': 50000,        # Number of training samples
    'anomaly_ratio': 0.15,     # Percentage of anomalies
    'n_servers': 5,            # Number of servers
    'sequence_length': 60      # Time series sequence length
}
```

### Model Configuration
```python
'anomaly_detection': {
    'train_lstm': True,        # Train LSTM model
    'train_autoencoder': True, # Train Autoencoder model
    'train_random_forest': True, # Train Random Forest model
    'epochs': 50,              # Training epochs
    'batch_size': 32          # Batch size
}
```

### RL Configuration
```python
'reinforcement_learning': {
    'episodes': 500,           # Number of training episodes
    'max_steps': 500,          # Maximum steps per episode
    'learning_rate': 0.001,    # Learning rate
    'gamma': 0.95,             # Discount factor
    'epsilon_decay': 0.995     # Epsilon decay rate
}
```

## 🔧 Troubleshooting

### Common Issues

#### 1. Memory Issues
```python
# Reduce dataset size
config['data']['n_samples'] = 20000
config['data']['n_servers'] = 3

# Reduce model complexity
config['anomaly_detection']['epochs'] = 30
config['reinforcement_learning']['episodes'] = 300
```

#### 2. Training Time
```python
# Use smaller models
config['anomaly_detection']['epochs'] = 20
config['reinforcement_learning']['episodes'] = 200
config['explainability']['n_samples'] = 1000
```

#### 3. Package Installation
```python
# Install packages individually
!pip install tensorflow
!pip install torch
!pip install scikit-learn
!pip install pandas numpy matplotlib seaborn
!pip install lime shap gym
```

### Performance Optimization

#### 1. GPU Usage
```python
# Check GPU availability
import tensorflow as tf
print("GPU Available: ", tf.config.list_physical_devices('GPU'))
```

#### 2. Memory Management
```python
# Clear memory between training phases
import gc
gc.collect()
```

#### 3. Batch Processing
```python
# Process data in batches
batch_size = 1000
for i in range(0, len(data), batch_size):
    batch = data[i:i+batch_size]
    # Process batch
```

## 📊 Monitoring Training Progress

### Real-time Monitoring
```python
# Monitor training progress
import matplotlib.pyplot as plt

# Plot RL training progress
plt.plot(results['rl_scores'])
plt.title('RL Training Progress')
plt.xlabel('Episode')
plt.ylabel('Score')
plt.show()
```

### Log Analysis
```python
# View training logs
for log_entry in orchestrator.training_log:
    print(f"{log_entry['timestamp']}: {log_entry['message']}")
```

## 🎯 Expected Training Time

### Google Colab (Free Tier)
- **Anomaly Detection**: 10-20 minutes
- **Reinforcement Learning**: 15-30 minutes
- **Explainability**: 5-10 minutes
- **Total**: 30-60 minutes

### Google Colab (Pro/Pro+)
- **Anomaly Detection**: 5-10 minutes
- **Reinforcement Learning**: 8-15 minutes
- **Explainability**: 3-5 minutes
- **Total**: 15-30 minutes

## 📁 Output Files

### Models
- `models/lstm_model.h5` - LSTM anomaly detection model
- `models/autoencoder_model.h5` - Autoencoder model
- `models/random_forest_model.pkl` - Random Forest model
- `models/rl_agent_model.pth` - RL agent model
- `models/lime_explainer.pkl` - LIME explainer
- `models/shap_explainer.pkl` - SHAP explainer

### Plots
- `plots/rl_training_progress.png` - RL training progress
- `plots/training_summary.png` - Training summary
- `plots/explanation_sample_*.png` - Explanation visualizations

### Reports
- `reports/training_report_*.json` - Detailed training report
- `logs/training.log` - Training logs

## 🚀 Next Steps

### 1. Deploy Models
```python
# Load trained models
import joblib
import tensorflow as tf

# Load models
lstm_model = tf.keras.models.load_model('models/lstm_model.h5')
rf_model = joblib.load('models/random_forest_model.pkl')
```

### 2. Test on New Data
```python
# Test on new server data
predictions = lstm_model.predict(new_data)
anomaly_scores = rf_model.predict_proba(new_data)
```

### 3. Continuous Learning
```python
# Retrain with new data
orchestrator.retrain_with_new_data(new_data)
```

## 📞 Support

- **GitHub Issues**: Report bugs and request features
- **Documentation**: Check individual script documentation
- **Community**: Join discussions and share results

## 🎉 Success Indicators

### Training Success
- ✅ All models trained without errors
- ✅ RL agent shows improving scores
- ✅ Anomaly detection accuracy > 80%
- ✅ Explanations generated successfully

### Performance Success
- ✅ Models saved to disk
- ✅ Plots generated and saved
- ✅ Reports created with metrics
- ✅ Training logs available

---

**Happy Training! 🚀**

Your autonomous AI bot is ready to learn and heal servers automatically!
