# Network Intrusion Detection System (NIDS)

A demo web-based machine learning system for detecting network attacks using LSTM neural networks.

![Upload page with the dataset summary](docs/upload.png)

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


To try it, upload `data/nf_flows.csv` and click **Analyze Dataset**. Training on the full file takes a few minutes on a CPU.

## Results

Test set of 15,822 flows from `data/nf_flows.csv`:

![Accuracy 96.24%, macro F1 95.19%, 13 classes, 15,822 test flows](docs/metrics.png)

| Class | Precision | Recall | F1 |
|---|---|---|---|
| BACKDOOR | 84.1% | 97.7% | 90.4% |
| BENIGN | 100.0% | 99.6% | 99.8% |
| BOT | 100.0% | 100.0% | 100.0% |
| BRUTEFORCE | 98.8% | 100.0% | 99.4% |
| DDOS | 99.8% | 99.8% | 99.8% |
| DOS | 100.0% | 100.0% | 100.0% |
| MITM | 54.5% | 97.2% | 69.9% |
| RANSOMWARE | 97.0% | 99.8% | 98.4% |
| RECON | 99.8% | 99.0% | 99.4% |
| SCANNING | 96.5% | 99.0% | 97.7% |
| SHELLCODE | 94.6% | 98.6% | 96.6% |
| THEFT | 97.9% | 99.6% | 98.7% |
| Web attack | 98.3% | 78.8% | 87.4% |

![Confusion matrix](docs/confusion-matrix.png)

- 0.4% of benign flows are flagged as attacks, and fewer than 0.1% of attacks are classified as benign.
- The main weakness is the `Web attack` class: 394 of its 2,440 test flows are predicted as `MITM`, which brings `MITM` precision down to 54.5%.
- These scores come from a single split of one dataset. They don't show how the model would perform on another network.

## Dataset

`data/nf_flows.csv` contains 81,951 flows: 41,002 benign and 40,949 from 17 attack labels, grouped into 12 attack classes. Its features and labels match NF-UQ-NIDS-v2, one of the [NetFlow datasets of the University of Queensland](https://staff.itee.uq.edu.au/marius/NIDS_datasets/):

> M. Sarhan, S. Layeghy, M. Portmann, "Towards a Standard Feature Set for Network Intrusion Detection System Datasets", Mobile Networks and Applications, 2022. https://doi.org/10.1007/s11036-021-01843-0

It is included for academic use only. See the dataset page for its terms.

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

1. Duplicate flows are removed, then the dataset is split into 60% train, 20% validation and 20% test, stratified by class.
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
├── data/               # Dataset used for the results
├── docs/               # Screenshots
├── uploads/            # Dataset storage
├── models/             # Trained models
├── exports/            # Generated exports
└── logs/               # Application logs (created at startup)
```



