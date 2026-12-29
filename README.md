# Network Intrusion Detection System (NIDS)

A demo web-based machine learning system for detecting network attacks using LSTM neural networks.

## Features

- Upload network traffic datasets (CSV format)
- Automatic preprocessing with SMOTE and PCA
- LSTM-based classification of 12 attack types, plus benign traffic
- Real-time performance metrics and visualizations
- Interactive web dashboard with dark mode


## Traffic Classes
1. **BENIGN** - Normal network traffic (no attack detected)
2. **Web attack** - Infiltration, Fuzzers, Analysis, Generic, Exploits, injection, XSS
3. **BACKDOOR** - Unauthorized remote access
4. **SCANNING** - Network reconnaissance
5. **MITM** - Man-in-the-middle attacks
6. **DOS** - Denial of service attacks
7. **DDOS** - Distributed denial of service attacks
8. **BRUTEFORCE** - Password/credential attacks
9. **THEFT** - Data exfiltration
10. **RECON** - Reconnaissance activities
11. **SHELLCODE** - Code injection attacks
12. **RANSOMWARE** - Encryption-based attacks
13. **BOT** - Botnet activities

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run the application
python app.py
```

Access the dashboard at `http://localhost:5000`

The server only listens on the local machine, with debug mode off. For development:

- `FLASK_DEBUG=1` enables the debugger. Never use it on a shared network, it allows remote code execution.
- `NIDS_HOST=0.0.0.0` makes the app reachable from other machines. There is no authentication.


## Dataset Format

CSV file with 41 network features including:
- Port numbers, protocols, bytes/packets transferred
- TCP flags, flow duration, TTL values
- Throughput, window sizes, ICMP/DNS parameters
- **Required columns**: `Label`, `Attack`
- IP address columns are ignored, and all other features must be numeric

### Dataset Requirements
Network traffic data in CSV format with the following features:
- Network layer: Source/destination ports, protocols (TCP/UDP/ICMP)
- Transport layer: TCP flags, window sizes, retransmissions
- Flow metrics: Duration, bytes/packets in/out, throughput
- Application layer: DNS queries, FTP commands, ICMP types
- Statistical features: Min/max TTL, packet length distributions

## Model Architecture

- **LSTM layers**: 2 layers with 128 hidden units
- **Regularization**: 20% dropout, batch normalization
- **Training**: up to 15 epochs, Adam optimizer (lr=0.001), best epoch kept
- **Preprocessing**: StandardScaler → SMOTE → PCA (95% variance)

## Evaluation

1. The dataset is split into 60% train, 20% validation and 20% test, stratified by class.
2. The scaler, SMOTE and PCA are fitted on the training set only. Validation and test sets contain only real flows, with the real class distribution.
3. The best epoch is chosen on the validation loss.
4. Metrics are computed once, on the test set.

Applying SMOTE before the split would put synthetic copies of the same flows in both train and test, and inflate the scores.

Macro F1 is shown next to accuracy because traffic is imbalanced: a model that always answers `BENIGN` can have a high accuracy. Classes with fewer than 10 rows are not evaluated and are listed in the results.

## Project Structure

```
nids/
├── app.py              # Main Flask app & ML pipeline
├── templates/          # HTML interface
├── static/js/          # JavaScript frontend
├── uploads/            # Dataset storage
├── models/             # Trained models
├── exports/            # Generated exports
└── logs/               # Application logs (created at startup)
```



