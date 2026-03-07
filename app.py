import os
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import seaborn as sns
import base64
import io
import logging
import json
from datetime import datetime
from json import JSONEncoder
from flask import Flask, request, jsonify, send_from_directory, render_template, send_file
from flask_cors import CORS
from werkzeug.utils import secure_filename
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch.utils.data import Dataset, DataLoader, TensorDataset
from imblearn.over_sampling import SMOTE
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for headless environments



class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.bool_):
            return bool(obj)
        return super().default(obj)

def json_safe_convert(obj):
    """
    Recursively convert complex objects to JSON-safe types
    """
    if isinstance(obj, (np.integer, np.int32, np.int64)):
        return int(obj)
    elif isinstance(obj, (np.float64, np.float32)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, np.bool_):
        return bool(obj)
    elif isinstance(obj, dict):
        return {k: json_safe_convert(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [json_safe_convert(v) for v in obj]
    elif isinstance(obj, set):
        return list(obj)
    return obj

def json_response(data):
    """
    Create a JSON-safe response
    """
    return jsonify(json_safe_convert(data))



# Configure logging
logging.basicConfig(
    filename='logs/nids.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

# Initialize Flask app
app = Flask(__name__, static_folder='static', template_folder='templates')
CORS(app, resources={r"/*": {"origins": "*"}})

def convert_numpy(obj):
    """
    Recursively convert NumPy types to JSON-serializable types
    """
    if isinstance(obj, (np.int64, np.int32, np.integer)):
        return int(obj)
    elif isinstance(obj, (np.float64, np.float32, np.floating)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {k: convert_numpy(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy(v) for v in obj]
    elif isinstance(obj, np.bool_):
        return bool(obj)
    return obj

class CustomJSONEncoder(JSONEncoder):
    def default(self, obj):
        return convert_numpy(obj)


# Configuration
class Config:
    UPLOAD_FOLDER = 'uploads/'
    ALLOWED_EXTENSIONS = {'csv'}
    MODEL_FOLDER = 'models/'
    EXPORT_FOLDER = 'exports/'
    MAX_CONTENT_LENGTH = 100 * 1024 * 1024  # 100MB limit
    
    MODEL_PARAMS = {
        'hidden_dim': 128,
        'num_layers': 2,
        'dropout': 0.2,
        'batch_size': 64,
        'epochs': 15,  # Increased epochs for better training
        'learning_rate': 0.001
    }

app.config.from_object(Config)
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['MODEL_FOLDER'], exist_ok=True)
os.makedirs(app.config['EXPORT_FOLDER'], exist_ok=True)

# Enhanced LSTM Model
class EnhancedLSTMClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers, dropout=0.2):
        super(EnhancedLSTMClassifier, self).__init__()
        self.lstm = nn.LSTM(
            input_dim, 
            hidden_dim, 
            num_layers, 
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        self.dropout = nn.Dropout(dropout)
        self.batch_norm = nn.BatchNorm1d(hidden_dim)
        self.fc = nn.Linear(hidden_dim, hidden_dim // 2)
        self.fc2 = nn.Linear(hidden_dim // 2, output_dim)
        self.relu = nn.ReLU()

    def forward(self, x):
        _, (hn, _) = self.lstm(x.unsqueeze(1))
        out = self.dropout(hn[-1])
        out = self.batch_norm(out)
        out = self.relu(self.fc(out))
        out = self.fc2(out)
        return out

# Model Training Utilities
class ModelTrainer:
    def __init__(self, model, criterion, optimizer, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device
        self.model.to(device)
        self.metrics = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}

    def train_epoch(self, train_loader):
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0

        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(self.device), target.to(self.device)
            self.optimizer.zero_grad()
            output = self.model(data)
            loss = self.criterion(output, target)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()

        return total_loss / len(train_loader), 100. * correct / total

    def validate_epoch(self, val_loader):
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0

        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = self.model(data)
                loss = self.criterion(output, target)
                total_loss += loss.item()
                _, predicted = output.max(1)
                total += target.size(0)
                correct += predicted.eq(target).sum().item()

        return total_loss / len(val_loader), 100. * correct / total

# Data Preprocessing
def preprocess_dataset(df):
    attack_group = {
        'Infilteration': 'Web attack',
        'Fuzzers': 'Web attack',
        'Generic': 'Web attack',
        'injection': 'Web attack',
        'Analysis': 'Web attack',
        'xss': 'Web attack',
        'Benign': 'BENIGN',
        'backdoor': 'BACKDOOR',
        'scanning': 'SCANNING',
        'mitm': 'MITM',
        'dos': 'DOS',
        'ddos': 'DDOS',
        'bruteforce': 'BRUTEFORCE',
        'Theft': 'THEFT',
        'Reconnaissance': 'RECON',
        'Shellcode': 'SHELLCODE',
        'ransomware': 'RANSOMWARE',
        'Bot': 'BOT'
    }
    
    df['Attack'] = df['Attack'].map(attack_group)
    X = df.drop(columns=['Label', 'Attack'])
    y = df['Attack']
    
    
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y)
    # Apply SMOTE for class imbalance
    
    smote = SMOTE(sampling_strategy='auto', random_state=42)
    X_resampled, y_resampled = smote.fit_resample(X, y)
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_resampled)
    
    pca = PCA(n_components=0.95)
    X_pca = pca.fit_transform(X_scaled)
    
    return X_pca, y_resampled, label_encoder, pca, scaler

# Routes
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_dataset():
    try:
        if 'file' not in request.files:
            return json_response({"error": "No file uploaded"}), 400
        
        file = request.files['file']
        if file.filename == '':
            return json_response({"error": "No selected file"}), 400
        
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        df = pd.read_csv(filepath)
        
        summary = {
            'rows': len(df),
            'columns': len(df.columns),
            'attack_types': df['Attack'].nunique(),
            'attack_counts': dict(df['Attack'].value_counts())
        }
        
        logging.info(f"Dataset uploaded successfully: {filename}")
        return json_response({"summary": summary})
    
    except Exception as e:
        logging.error(f"Error during upload: {str(e)}")
        return jsonify({"error": str(e)}), 500

@app.route('/analyze', methods=['POST'])
def analyze_dataset():
    try:
        files = os.listdir(app.config['UPLOAD_FOLDER'])
        if not files:
            return jsonify({"error": "No dataset uploaded"}), 400
        
        latest_file = max([os.path.join(app.config['UPLOAD_FOLDER'], f) for f in files], key=os.path.getctime)
        
        df = pd.read_csv(latest_file)
        X_pca, y_resampled, label_encoder, pca, scaler = preprocess_dataset(df)
        
        X_train, X_test, y_train, y_test = train_test_split(X_pca, y_resampled, test_size=0.2, random_state=42)
        
        # Create DataLoaders
        train_dataset = TensorDataset(
            torch.tensor(X_train, dtype=torch.float32),
            torch.tensor(y_train, dtype=torch.long)
        )
        test_dataset = TensorDataset(
            torch.tensor(X_test, dtype=torch.float32),
            torch.tensor(y_test, dtype=torch.long)
        )
        
        train_loader = DataLoader(train_dataset, batch_size=Config.MODEL_PARAMS['batch_size'], shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=Config.MODEL_PARAMS['batch_size'])
        
        # Initialize model
        model = EnhancedLSTMClassifier(
            input_dim=X_train.shape[1],
            hidden_dim=Config.MODEL_PARAMS['hidden_dim'],
            output_dim=len(np.unique(y_train)),
            num_layers=Config.MODEL_PARAMS['num_layers'],
            dropout=Config.MODEL_PARAMS['dropout']
        )
        
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=Config.MODEL_PARAMS['learning_rate'])
        
        # Train model
        trainer = ModelTrainer(model, criterion, optimizer)
        best_val_acc = 0
        
        for epoch in range(Config.MODEL_PARAMS['epochs']):
            train_loss, train_acc = trainer.train_epoch(train_loader)
            val_loss, val_acc = trainer.validate_epoch(test_loader)
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save({
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'label_encoder': label_encoder,
                    'pca': pca,
                    'scaler': scaler
                }, os.path.join(app.config['MODEL_FOLDER'], 'best_model.pth'))
        
        # Generate results
        model.eval()
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for X_batch, y_batch in test_loader:
                outputs = model(X_batch)
                _, preds = torch.max(outputs, 1)
                all_preds.extend(preds.numpy())
                all_labels.extend(y_batch.numpy())
        
        accuracy = accuracy_score(all_labels, all_preds)
        cr = classification_report(all_labels, all_preds, output_dict=True)
        cm = confusion_matrix(all_labels, all_preds)
        
        # Generate plots
        plots = generate_plots(X_pca, y_resampled, model, X_test, y_test, label_encoder)
        
        results = {
            "accuracy": accuracy,
            "metrics": {
                attack_type: {
                    'precision': stats['precision'],
                    'recall': stats['recall'],
                    'f1_score': stats['f1-score']
                }
                for attack_type, stats in cr.items()
                if attack_type not in ['accuracy', 'macro avg', 'weighted avg']
            },
            "confusion_matrix": {
                label_encoder.inverse_transform([i])[0]: {
                    label_encoder.inverse_transform([j])[0]: count
                    for j, count in enumerate(row)
                }
                for i, row in enumerate(cm)
            },
            "plots": plots,
            "total_traffic": len(all_labels),
            "attack_types": len(np.unique(all_labels))
        }
        
        # Use the new conversion method
        converted_results = json_safe_convert(results)
        
        logging.info("Analysis completed successfully")
        return json_response({"results": converted_results})
    
    except Exception as e:
        logging.error(f"Error during analysis: {str(e)}")
        return jsonify({"error": str(e)}), 500



def generate_plots(X_pca, y_resampled, model, X_test, y_test, label_encoder):
    plots = {}
    
    # Class Distribution
    plt.figure(figsize=(10, 6))
    unique, counts = np.unique(y_resampled, return_counts=True)
    plt.bar([label_encoder.inverse_transform([u])[0] for u in unique], counts)
    plt.title('Dataset Class Distribution')
    plt.xlabel('Attack Type')
    plt.ylabel('Count')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plots['class_distribution'] = plot_to_base64(plt)
    plt.close()
    
    # Confusion Matrix
    model.eval()
    with torch.no_grad():
        X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
        outputs = model(X_test_tensor)
        _, preds = torch.max(outputs, 1)
    
    cm = confusion_matrix(y_test, preds.numpy())
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=label_encoder.classes_,
                yticklabels=label_encoder.classes_)
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plots['confusion_matrix'] = plot_to_base64(plt)
    plt.close()
    
    # Prediction Distribution
    plt.figure(figsize=(10, 6))
    unique, counts = np.unique(preds.numpy(), return_counts=True)
    plt.bar([label_encoder.inverse_transform([u])[0] for u in unique], counts)
    plt.title('Predicted Attack Distribution')
    plt.xlabel('Attack Type')
    plt.ylabel('Count')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plots['prediction_distribution'] = plot_to_base64(plt)
    plt.close()
    
    return plots

def plot_to_base64(plt):
    buffer = io.BytesIO()
    plt.savefig(buffer, format='png', bbox_inches='tight')
    buffer.seek(0)
    image_png = buffer.getvalue()
    buffer.close()
    return base64.b64encode(image_png).decode('utf-8')

# Error Handling Middleware
@app.errorhandler(413)
def request_entity_too_large(error):
    return jsonify({"error": "File too large. Maximum file size is 100MB"}), 413

@app.errorhandler(500)
def internal_server_error(error):
    logging.error(f"Internal Server Error: {str(error)}")
    return jsonify({"error": "An unexpected error occurred. Please try again."}), 500

# Main Execution
if __name__ == '__main__':
    # Ensure all necessary directories exist
    for directory in [Config.UPLOAD_FOLDER, Config.MODEL_FOLDER, Config.EXPORT_FOLDER, 'logs']:
        os.makedirs(directory, exist_ok=True)
    
    print("\n🚀 NIDS System is running!")
    print("📊 Access the dashboard at: http://localhost:5000")
    print("✨ Ready to analyze network traffic!\n")
    
    # Suppress warnings
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    
    # Run the Flask app
    app.run(
        debug=True, 
        port=5000, 
        host='0.0.0.0'  # Allow external access
    )