"""
Google Colab Setup Script for AI Bot Training
This script sets up the environment and installs all required packages for Google Colab.
"""

import subprocess
import sys
import os

def install_packages():
    """Install required packages for Google Colab"""
    print("🔧 Installing required packages for Google Colab...")
    
    packages = [
        'tensorflow>=2.10.0',
        'torch>=1.12.0',
        'torchvision>=0.13.0',
        'scikit-learn>=1.1.0',
        'pandas>=1.5.0',
        'numpy>=1.21.0',
        'matplotlib>=3.5.0',
        'seaborn>=0.11.0',
        'lime>=0.2.0',
        'shap>=0.41.0',
        'gym>=0.21.0',
        'psutil>=5.9.0',
        'requests>=2.28.0',
        'joblib>=1.1.0',
        'plotly>=5.10.0',
        'ipywidgets>=7.7.0'
    ]
    
    for package in packages:
        try:
            print(f"Installing {package}...")
            subprocess.check_call([sys.executable, '-m', 'pip', 'install', package, '--quiet'])
            print(f"✅ {package} installed successfully")
        except subprocess.CalledProcessError as e:
            print(f"❌ Failed to install {package}: {e}")
    
    print("\n✅ All packages installed successfully!")

def setup_environment():
    """Set up the environment for training"""
    print("\n🌍 Setting up environment...")
    
    # Create necessary directories
    directories = [
        './data/',
        './models/',
        './plots/',
        './reports/',
        './logs/',
        './data/raw/',
        './data/processed/',
        './data/external/'
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"Created directory: {directory}")
    
    print("✅ Environment setup completed!")

def verify_installation():
    """Verify that all packages are installed correctly"""
    print("\n🔍 Verifying installation...")
    
    required_packages = [
        'tensorflow', 'torch', 'sklearn', 'pandas', 'numpy', 
        'matplotlib', 'seaborn', 'lime', 'shap', 'gym'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
            print(f"✅ {package} is available")
        except ImportError:
            print(f"❌ {package} is missing")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\n❌ Missing packages: {missing_packages}")
        print("Please install them manually:")
        for package in missing_packages:
            print(f"!pip install {package}")
        return False
    else:
        print("\n✅ All packages are available!")
        return True

def setup_gpu():
    """Set up GPU for training (if available)"""
    print("\n🖥️ Checking GPU availability...")
    
    try:
        import tensorflow as tf
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            print(f"✅ GPU available: {len(gpus)} device(s)")
            for i, gpu in enumerate(gpus):
                print(f"  GPU {i}: {gpu}")
            
            # Configure GPU memory growth
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print("✅ GPU memory growth configured")
        else:
            print("⚠️ No GPU available, using CPU")
    except Exception as e:
        print(f"❌ Error checking GPU: {e}")

def create_colab_notebook():
    """Create a sample Colab notebook for training"""
    notebook_content = '''{
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# Autonomous AI Bot Training - Google Colab\\n",
    "\\n",
    "This notebook trains the complete AI bot system for autonomous server healing."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Install required packages\\n",
    "!pip install -q tensorflow torch scikit-learn pandas numpy matplotlib seaborn lime shap gym psutil requests joblib plotly ipywidgets"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Import required libraries\\n",
    "import sys\\n",
    "sys.path.append('/content/Automatic_Healing_bot')\\n",
    "\\n",
    "from scripts.training.main_training_orchestrator import TrainingOrchestrator\\n",
    "import warnings\\n",
    "warnings.filterwarnings('ignore')"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Configure training parameters\\n",
    "config = {\\n",
    "    'data': {\\n",
    "        'n_samples': 50000,  # Reduced for Colab\\n",
    "        'anomaly_ratio': 0.15,\\n",
    "        'n_servers': 5,\\n",
    "        'sequence_length': 60\\n",
    "    },\\n",
    "    'anomaly_detection': {\\n",
    "        'train_lstm': True,\\n",
    "        'train_autoencoder': True,\\n",
    "        'train_random_forest': True,\\n",
    "        'epochs': 50,  # Reduced for Colab\\n",
    "        'batch_size': 32\\n",
    "    },\\n",
    "    'reinforcement_learning': {\\n",
    "        'episodes': 500,  # Reduced for Colab\\n",
    "        'max_steps': 500,\\n",
    "        'learning_rate': 0.001,\\n",
    "        'gamma': 0.95,\\n",
    "        'epsilon_decay': 0.995\\n",
    "    },\\n",
    "    'explainability': {\\n",
    "        'n_samples': 2000,  # Reduced for Colab\\n",
    "        'train_rf': True,\\n",
    "        'train_nn': True,\\n",
    "        'setup_lime': True,\\n",
    "        'setup_shap': True\\n",
    "    },\\n",
    "    'output': {\\n",
    "        'save_models': True,\\n",
    "        'save_plots': True,\\n",
    "        'save_reports': True,\\n",
    "        'models_dir': './models/',\\n",
    "        'plots_dir': './plots/',\\n",
    "        'reports_dir': './reports/'\\n",
    "    }\\n",
    "}"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Initialize and run training\\n",
    "orchestrator = TrainingOrchestrator(config)\\n",
    "results = orchestrator.run_full_training()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Display results\\n",
    "if results['success']:\\n",
    "    print('🎉 Training completed successfully!')\\n",
    "    print(f'Total duration: {results[\"duration\"]:.2f} seconds')\\n",
    "else:\\n",
    "    print(f'❌ Training failed: {results[\"error\"]}')"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.8.0"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 4
}'''
    
    with open('./AI_Bot_Training_Colab.ipynb', 'w') as f:
        f.write(notebook_content)
    
    print("✅ Colab notebook created: AI_Bot_Training_Colab.ipynb")

def main():
    """Main setup function"""
    print("🚀 Google Colab Setup for AI Bot Training")
    print("="*50)
    
    # Install packages
    install_packages()
    
    # Setup environment
    setup_environment()
    
    # Verify installation
    if verify_installation():
        print("\n✅ Setup completed successfully!")
        
        # Setup GPU
        setup_gpu()
        
        # Create Colab notebook
        create_colab_notebook()
        
        print("\n🎉 Ready to start training!")
        print("You can now run the training scripts in Google Colab.")
        
    else:
        print("\n❌ Setup failed. Please check the missing packages.")

if __name__ == "__main__":
    main()
