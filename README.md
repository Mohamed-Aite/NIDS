# Network Intrusion Detection System (NIDS)

A demo web-based machine learning system for detecting network attacks using LSTM neural networks.

## Features

- Upload network traffic datasets (CSV format)
- Automatic preprocessing with SMOTE and PCA
- LSTM-based classification of 11 attack types
- Real-time performance metrics and visualizations
- Interactive web dashboard with dark mode


## Attack Types:
1. **BENIGN** - Normal network traffic (no attack detected)
2. **Web attack** - Infiltration, Fuzzers, Generic exploits, SQL injection, XSS
3. **BACKDOOR** - Unauthorized remote access
4. **SCANNING** - Network reconnaissance
5. **MITM** - Man-in-the-middle attacks
6. **DOS/DDOS** - Denial of service attacks
7. **BRUTEFORCE** - Password/credential attacks
8. **THEFT** - Data exfiltration
9. **RECON** - Reconnaissance activities
10. **SHELLCODE** - Code injection attacks
11. **RANSOMWARE** - Encryption-based attacks
12. **BOT** - Botnet activities
## Quick Start

```bash
# Install dependencies
pip install flask flask-cors torch pandas numpy scikit-learn matplotlib seaborn imbalanced-learn

# Run the application
python app.py
```

Access the dashboard at `http://localhost:5000`


## Dataset Format

CSV file with 41 network features including:
- Port numbers, protocols, bytes/packets transferred
- TCP flags, flow duration, TTL values
- Throughput, window sizes, ICMP/DNS parameters
- **Required columns**: `Label`, `Attack`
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
- **Training**: 15 epochs, Adam optimizer (lr=0.001)
- **Preprocessing**: StandardScaler → SMOTE → PCA (95% variance)

## Project Structure

```
nids/
├── app.py              # Main Flask app & ML pipeline
├── templates/          # HTML interface
├── static/js/          # JavaScript frontend
├── uploads/            # Dataset storage
├── models/             # Trained models
└── logs/               # Application logs
```



