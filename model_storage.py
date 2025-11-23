"""
Model persistence and versioning system
"""
import pickle
import os
from datetime import datetime
import database as db

MODELS_DIR = 'models'

def ensure_models_dir():
    """Ensure models directory exists"""
    if not os.path.exists(MODELS_DIR):
        os.makedirs(MODELS_DIR)

def save_model(model, model_type, version):
    """
    Save trained model to disk
    
    Args:
        model: Trained sklearn model
        model_type: 'classification' or 'regression' or 'anomaly'
        version: Version string (e.g., 'clf_v20241123_120000')
    """
    ensure_models_dir()
    filename = f"{MODELS_DIR}/{model_type}_{version}.pkl"
    
    with open(filename, 'wb') as f:
        pickle.dump(model, f)
    
    return filename

def load_model(model_type, version):
    """
    Load trained model from disk
    
    Args:
        model_type: 'classification' or 'regression' or 'anomaly'
        version: Version string
    
    Returns:
        Loaded sklearn model or None if not found
    """
    filename = f"{MODELS_DIR}/{model_type}_{version}.pkl"
    
    if not os.path.exists(filename):
        return None
    
    with open(filename, 'rb') as f:
        model = pickle.load(f)
    
    return model

def get_latest_model(model_type):
    """
    Get the latest trained model of a given type
    
    Args:
        model_type: 'classification' or 'regression' or 'anomaly'
    
    Returns:
        (model, version) tuple or (None, None) if no models found
    """
    ensure_models_dir()
    
    # Get all model files of this type
    files = [f for f in os.listdir(MODELS_DIR) if f.startswith(f"{model_type}_") and f.endswith('.pkl')]
    
    if not files:
        return None, None
    
    # Sort by filename (which includes timestamp) to get latest
    files.sort(reverse=True)
    latest_file = files[0]
    
    # Extract version from filename
    version = latest_file.replace(f"{model_type}_", "").replace(".pkl", "")
    
    # Load the model
    model = load_model(model_type, version)
    
    return model, version

def list_model_versions(model_type):
    """
    List all available versions of a model type
    
    Args:
        model_type: 'classification' or 'regression' or 'anomaly'
    
    Returns:
        List of version strings
    """
    ensure_models_dir()
    
    files = [f for f in os.listdir(MODELS_DIR) if f.startswith(f"{model_type}_") and f.endswith('.pkl')]
    versions = [f.replace(f"{model_type}_", "").replace(".pkl", "") for f in files]
    versions.sort(reverse=True)
    
    return versions

def delete_old_models(model_type, keep=5):
    """
    Delete old model versions, keeping only the most recent ones
    
    Args:
        model_type: 'classification' or 'regression' or 'anomaly'
        keep: Number of recent versions to keep (default: 5)
    """
    versions = list_model_versions(model_type)
    
    if len(versions) <= keep:
        return
    
    # Delete old versions
    for version in versions[keep:]:
        filename = f"{MODELS_DIR}/{model_type}_{version}.pkl"
        if os.path.exists(filename):
            os.remove(filename)
