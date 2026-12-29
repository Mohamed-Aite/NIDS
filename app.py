import copy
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
from werkzeug.exceptions import HTTPException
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



# Configure logging (the folder is not in git, so it has to be created first)
os.makedirs('logs', exist_ok=True)
logging.basicConfig(
    filename='logs/nids.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

# Initialize Flask app
app = Flask(__name__, static_folder='static', template_folder='templates')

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

    # Classes below this size cannot be split and oversampled reliably
    MIN_CLASS_SAMPLES = 10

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
# Keys are lowercase: datasets spell the same attack differently (dos / DoS)
ATTACK_GROUPS = {
    'benign': 'BENIGN',
    'infilteration': 'Web attack',
    'fuzzers': 'Web attack',
    'generic': 'Web attack',
    'exploits': 'Web attack',
    'injection': 'Web attack',
    'analysis': 'Web attack',
    'xss': 'Web attack',
    'backdoor': 'BACKDOOR',
    'scanning': 'SCANNING',
    'mitm': 'MITM',
    'dos': 'DOS',
    'ddos': 'DDOS',
    'bruteforce': 'BRUTEFORCE',
    'brute force': 'BRUTEFORCE',
    'password': 'BRUTEFORCE',
    'theft': 'THEFT',
    'reconnaissance': 'RECON',
    'shellcode': 'SHELLCODE',
    'ransomware': 'RANSOMWARE',
    'bot': 'BOT'
}

REQUIRED_COLUMNS = ['Label', 'Attack']
# Addresses identify hosts, not behaviour: the model would memorize them
IP_COLUMNS = ['IPV4_SRC_ADDR', 'IPV4_DST_ADDR']


class DatasetError(ValueError):
    """Problem with the uploaded dataset, safe to show to the user"""


def check_columns(df):
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DatasetError(f"Missing required columns: {', '.join(missing)}")


def clean_dataset(df):
    """
    Group the attack labels and remove rows that cannot be used.
    Returns the features, the labels and the classes that were too small.
    """
    check_columns(df)

    names = df['Attack'].astype(str).str.strip()
    y = names.str.lower().map(ATTACK_GROUPS)
    unknown = sorted(names[y.isna()].unique())
    if unknown:
        raise DatasetError(f"Unknown attack labels: {', '.join(unknown[:10])}")

    X = df.drop(columns=REQUIRED_COLUMNS + IP_COLUMNS, errors='ignore')
    text_columns = list(X.select_dtypes(exclude=['number', 'bool']).columns)
    if text_columns:
        raise DatasetError(f"Non-numeric feature columns: {', '.join(text_columns[:10])}")

    valid = np.isfinite(X.to_numpy(dtype=float)).all(axis=1)
    X, y = X[valid], y[valid]

    # The same flow must not end up in both the training and the test set
    unique = ~X.assign(Attack=y).duplicated()
    X, y = X[unique], y[unique]

    counts = y.value_counts()
    skipped = sorted(counts[counts < Config.MIN_CLASS_SAMPLES].index)
    keep = ~y.isin(skipped)
    X, y = X[keep], y[keep]
    if y.nunique() < 2:
        raise DatasetError(
            f"At least 2 classes with {Config.MIN_CLASS_SAMPLES} or more rows are required")

    return X, y, skipped


def prepare_data(X, y):
    """
    Split first (60% train, 20% validation, 20% test), then fit the scaler,
    SMOTE and PCA on the training set only. Validation and test sets keep
    real flows and the real class distribution.
    """
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.25, stratify=y_train, random_state=42)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)

    # Apply SMOTE for class imbalance
    smote = SMOTE(sampling_strategy='auto', random_state=42)
    X_train, y_train = smote.fit_resample(X_train, y_train)

    pca = PCA(n_components=0.95)
    X_train = pca.fit_transform(X_train)
    X_val = pca.transform(scaler.transform(X_val))
    X_test = pca.transform(scaler.transform(X_test))

    return (X_train, y_train), (X_val, y_val), (X_test, y_test), label_encoder, pca, scaler


def make_loader(X, y, training=False):
    dataset = TensorDataset(
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(y, dtype=torch.long)
    )
    batch_size = Config.MODEL_PARAMS['batch_size']
    # BatchNorm fails on a batch of one row, so drop an incomplete last batch
    return DataLoader(dataset, batch_size=batch_size, shuffle=training,
                      drop_last=training and len(dataset) > batch_size)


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
        extension = filename.rsplit('.', 1)[-1].lower() if '.' in filename else ''
        if extension not in app.config['ALLOWED_EXTENSIONS']:
            return json_response({"error": "Only CSV files are allowed"}), 400
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        try:
            df = pd.read_csv(filepath)
            check_columns(df)
        except ValueError as e:  # also covers pandas parsing errors
            os.remove(filepath)
            message = str(e) if isinstance(e, DatasetError) else "The file is not a valid CSV"
            return json_response({"error": message}), 400
        
        summary = {
            'rows': len(df),
            'columns': len(df.columns),
            'attack_types': df['Attack'].nunique(),
            'attack_counts': dict(df['Attack'].value_counts())
        }
        
        logging.info(f"Dataset uploaded successfully: {filename}")
        return json_response({"summary": summary})
    
    except HTTPException:
        raise  # keep the right status code (413 for a file that is too large)
    except Exception:
        logging.exception("Error during upload")
        return jsonify({"error": "Upload failed. See logs/nids.log for details."}), 500

@app.route('/analyze', methods=['POST'])
def analyze_dataset():
    try:
        files = [f for f in os.listdir(app.config['UPLOAD_FOLDER']) if f.lower().endswith('.csv')]
        if not files:
            return jsonify({"error": "No dataset uploaded"}), 400
        
        latest_file = max([os.path.join(app.config['UPLOAD_FOLDER'], f) for f in files], key=os.path.getctime)
        
        df = pd.read_csv(latest_file)
        X, y, skipped_classes = clean_dataset(df)
        train, val, test, label_encoder, pca, scaler = prepare_data(X, y)
        classes = label_encoder.classes_
        
        # Create DataLoaders
        torch.manual_seed(42)
        train_loader = make_loader(*train, training=True)
        val_loader = make_loader(*val)
        test_loader = make_loader(*test)
        
        # Initialize model
        model = EnhancedLSTMClassifier(
            input_dim=train[0].shape[1],
            hidden_dim=Config.MODEL_PARAMS['hidden_dim'],
            output_dim=len(classes),
            num_layers=Config.MODEL_PARAMS['num_layers'],
            dropout=Config.MODEL_PARAMS['dropout']
        )
        
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=Config.MODEL_PARAMS['learning_rate'])
        
        # Train model
        trainer = ModelTrainer(model, criterion, optimizer)
        best_val_loss = float('inf')
        best_state = None
        
        for epoch in range(Config.MODEL_PARAMS['epochs']):
            train_loss, train_acc = trainer.train_epoch(train_loader)
            val_loss, val_acc = trainer.validate_epoch(val_loader)
            
            if best_state is None or val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = copy.deepcopy(model.state_dict())
                torch.save({
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'label_encoder': label_encoder,
                    'pca': pca,
                    'scaler': scaler
                }, os.path.join(app.config['MODEL_FOLDER'], 'best_model.pth'))
        
        # Generate results with the best epoch, on data never used for training
        model.load_state_dict(best_state)
        model.eval()
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for X_batch, y_batch in test_loader:
                outputs = model(X_batch.to(trainer.device))
                _, preds = torch.max(outputs, 1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(y_batch.numpy())
        
        labels = np.arange(len(classes))
        accuracy = accuracy_score(all_labels, all_preds)
        cr = classification_report(all_labels, all_preds, labels=labels, target_names=classes,
                                   output_dict=True, zero_division=0)
        cm = confusion_matrix(all_labels, all_preds, labels=labels)
        
        # Generate plots
        plots = generate_plots(y, all_preds, cm, classes)
        
        results = {
            "accuracy": accuracy,
            "macro_f1": cr['macro avg']['f1-score'],
            "metrics": {
                name: {
                    'precision': cr[name]['precision'],
                    'recall': cr[name]['recall'],
                    'f1_score': cr[name]['f1-score']
                }
                for name in classes
            },
            "confusion_matrix": {
                actual: dict(zip(classes, row))
                for actual, row in zip(classes, cm)
            },
            "skipped_classes": skipped_classes,
            "plots": plots,
            "total_traffic": len(all_labels),
            "attack_types": len(np.unique(all_labels))
        }
        
        # Use the new conversion method
        converted_results = json_safe_convert(results)
        
        logging.info("Analysis completed successfully")
        return json_response({"results": converted_results})
    
    except DatasetError as e:
        return jsonify({"error": str(e)}), 400
    except Exception:
        logging.exception("Error during analysis")
        return jsonify({"error": "Analysis failed. See logs/nids.log for details."}), 500



def generate_plots(y, preds, cm, classes):
    plots = {}
    
    # Class Distribution
    plt.figure(figsize=(10, 6))
    counts = y.value_counts()
    plt.bar(counts.index, counts.values)
    plt.title('Dataset Class Distribution')
    plt.xlabel('Attack Type')
    plt.ylabel('Count')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plots['class_distribution'] = plot_to_base64(plt)
    plt.close()
    
    # Confusion Matrix
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=classes,
                yticklabels=classes)
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plots['confusion_matrix'] = plot_to_base64(plt)
    plt.close()
    
    # Prediction Distribution
    plt.figure(figsize=(10, 6))
    unique, counts = np.unique(preds, return_counts=True)
    plt.bar(classes[unique], counts)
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
    # The Werkzeug debugger allows remote code execution: keep it off by
    # default and listen on this machine only
    app.run(
        debug=os.environ.get('FLASK_DEBUG') == '1',
        port=5000,
        host=os.environ.get('NIDS_HOST', '127.0.0.1')
    )