# GRNLink: Gene Regulatory Network Inference

Minimal implementation for reproducing the main experiments in the GRNLink paper.

## Overview

GRNLink is a graph neural network method for inferring gene regulatory networks (GRNs) from single-cell RNA-seq data. It combines:
- **GAT-based encoder** with 2-layer attention
- **Jumping Knowledge aggregation**: concatenates first- and second-order representations
- **Dual-role prediction head**: separate MLPs for regulator and target embeddings
- **TF-aware augmentation**: biology-informed edge removal with direction-dependent probabilities
- **Contrastive learning**: dual-view training with TF-aware and uniform augmentation

## Installation

```bash
pip install -r requirements.txt
```

Or install dependencies manually:
```bash
pip install torch numpy pandas scipy scikit-learn
```

## Data Setup

Organize your data in the following structure (relative paths):

```
GRNLink/
├── Benchmark Datasets/
│   ├── Specific Dataset/
│   │   ├── hESC/
│   │   │   ├── TFs+500/
│   │   │   │   ├── BL--ExpressionData.csv
│   │   │   │   ├── TF.csv
│   │   │   │   └── ...
│   │   │   └── TFs+1000/
│   │   └── ...
│   ├── Non-Specific Dataset/
│   └── STRING Dataset/
├── Data/
│   ├── Specific/
│   │   ├── hESC 500/
│   │   │   ├── sample1/
│   │   │   │   ├── Train_set.csv
│   │   │   │   ├── Test_set.csv
│   │   │   │   └── Validation_set.csv
│   │   │   └── ...
│   │   └── ...
│   ├── Non-Specific/
│   └── STRING/
└── GRNLink.py
```

### Data Format

**Expression data** (`BL--ExpressionData.csv`):
- Rows: genes
- Columns: cells
- Values: normalized expression levels

**TF list** (`TF.csv`):
- Column `index`: TF gene indices

**Train/Val/Test splits** (`Train_set.csv`, etc.):
- Columns: `TF`, `Target`, `Label` (1 = positive edge, 0 = negative)
- Or with unnamed index: `,TF,Target,Label`

## Usage

### Basic Command

```bash
python GRNLink.py \
  --data_name hESC \
  --net_type Specific \
  --net_scale 1000 \
  --sample sample1 \
  --seed 42 \
  --device cuda:0
```

### Parameters

| Parameter | Choices | Description |
|-----------|---------|-------------|
| `--data_name` | `hESC`, `hHEP`, `mDC`, `mESC`, `mHSC-E`, `mHSC-GM`, `mHSC-L` | Cell type / dataset |
| `--net_type` | `Specific`, `Non-Specific`, `STRING` | Network type |
| `--net_scale` | `500`, `1000` | Number of top TFs |
| `--sample` | `sample1`–`sample5` | Data split |
| `--seed` | any integer | Random seed |
| `--device` | `cuda:0`, `cpu` | Computation device (default: `cuda:0`) |

### Example: Reproduce a Single Configuration

```bash
# mESC, Specific network, 1000 TFs, sample3, seed 42
python GRNLink.py --data_name mESC --net_type Specific --net_scale 1000 --sample sample3 --seed 42
```

Expected output:
```
Loading data: Benchmark Datasets/Specific Dataset/mESC/TFs+1000
Feature shape: (1620, 421)
TF set size: 628
...
Final Results:
  AUC:  0.xxxx
  AUPR: 0.xxxx
  EP:   0.xxxx
  EPR:  0.xxxx
```

## Fixed Hyperparameters

The following hyperparameters are hardcoded to match the paper's experimental setup:

- **Training**: 20 pre-training epochs + 30 main epochs
- **Learning rate**: 0.001 (main), 0.003 (pre-training)
- **Model dimensions**: hidden1=256, hidden2=128, hidden3=256, output=64
- **GAT heads**: 4 heads per layer
- **Edge removal probabilities**: TF→nonTF=0.35, nonTF→nonTF=0.20, nonTF→TF=0.10, TF→TF=0.20
- **Contrastive learning**: temperature τ=0.2, loss weight=0.5
- **Prediction head**: dot product similarity

## Evaluation Metrics

- **AUC**: Area Under ROC Curve
- **AUPR**: Area Under Precision-Recall Curve
- **EP**: Early Precision @ k (k = number of true positive edges)
- **EPR**: EP / edge density (relative to random baseline)



## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
