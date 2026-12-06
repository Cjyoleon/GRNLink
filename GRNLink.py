"""
GRNLink.py — Minimal entry point for GRNLink gene regulatory network inference.

Usage:
    python GRNLink.py --data_name hESC --net_type Specific --net_scale 1000 --sample sample1 --seed 42

Data layout (relative paths):
    Benchmark Datasets/<NetType> Dataset/<DataName>/TFs+<Scale>/
        BL--ExpressionData.csv, TF.csv, ...
    Data/<NetType>/<DataName> <Scale>/<Sample>/
        Train_set.csv, Test_set.csv, Validation_set.csv
"""

import argparse
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import Adam
from torch.optim.lr_scheduler import StepLR
import scipy.sparse as sp

from model import GRNLink
from augmentors import TFAwareEdgeRemoving, EdgeRemoving
from utils import scRNADataset, load_data, adj2sparse_tensor, Evaluation


# ── Fixed hyperparameters (paper defaults, not exposed via CLI) ──────────────
EPOCHS = 30
PRE_EPOCHS = 20
LR = 0.001
HIDDEN1_DIM = 256
HIDDEN2_DIM = 128
HIDDEN3_DIM = 256
OUTPUT_DIM = 64
NUM_HEAD1 = 4
NUM_HEAD2 = 4
ALPHA = 0.2
TAU = 0.2
P1 = 0.35   # TF → nonTF edge removal probability
P4 = 0.10   # nonTF → TF edge removal probability
PE_NON_TF_TO_NON_TF = 0.20
PE_TF_TO_TF = 0.20


class ConLoss(nn.Module):
    """Contrastive loss (InfoNCE-style) for dual-view training."""
    def __init__(self, tau=0.2):
        super().__init__()
        self.tau = tau

    def forward(self, h1, h2):
        h1 = F.normalize(h1, dim=1)
        h2 = F.normalize(h2, dim=1)
        large_number = 99999999.0
        pos_score = torch.sum(torch.mul(h1, h2), dim=1)
        pos_score = torch.exp(pos_score / self.tau)
        neg_score = torch.mm(h1, h2.T)
        neg_score = torch.exp(neg_score / self.tau)
        mask = torch.eye(h1.shape[0], device=h1.device)
        neg_score = torch.clamp(neg_score - mask * large_number, min=0)
        neg_score = torch.sum(neg_score, dim=1)
        loss = pos_score / (pos_score + neg_score + 1e-8)
        loss = -torch.log(loss)
        return torch.mean(loss)


def pretrain(data_feature, adj, model, train_load, epochs, device):
    """Stage 1: self-supervised pre-training on original graph."""
    optimizer = Adam(model.parameters(), lr=3e-3)
    scheduler = StepLR(optimizer, step_size=1, gamma=0.99)
    for epoch in range(epochs):
        model.train()
        loss_sum = 0.0
        for train_x, train_y in train_load:
            optimizer.zero_grad()
            train_y = train_y.to(device).view(-1, 1)
            _, _, _, pred1 = model(data_feature, adj, train_x)
            pred1 = torch.sigmoid(pred1)
            loss1 = F.binary_cross_entropy(pred1, train_y)
            loss1.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            loss_sum += loss1.item()
        scheduler.step()
        print(f'[Pre-train] Epoch {epoch+1}/{epochs} loss: {loss_sum:.5f}')
    return model


def train_main(data_feature, adj1, adj2, model, train_load, val_load, epochs, device):
    """Stage 2: contrastive learning with TF-aware and uniform augmentation views."""
    optimizer = Adam(model.parameters(), lr=LR)
    contrast_model = ConLoss(tau=TAU)
    best_auc = 0.0

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for train_x, train_y in train_load:
            optimizer.zero_grad()
            train_y = train_y.to(device).view(-1, 1)

            embed1, _, _, pred1 = model(data_feature, adj1, train_x)
            embed2, _, _, pred2 = model(data_feature, adj2, train_x)

            con_loss = contrast_model(h1=embed1, h2=embed2)
            pred1 = torch.sigmoid(pred1)
            pred2 = torch.sigmoid(pred2)

            loss_bce1 = F.binary_cross_entropy(pred1, train_y)
            loss_bce2 = F.binary_cross_entropy(pred2, train_y)
            loss = loss_bce1 + loss_bce2 + 0.5 * con_loss

            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            running_loss += loss.item()

        # Validation evaluation for best checkpoint selection
        model.eval()
        with torch.no_grad():
            val_x, val_y = val_load.dataset[:]
            val_x = torch.from_numpy(val_x.astype(np.int64)).to(device)
            val_y = torch.from_numpy(val_y.astype(np.float32)).to(device).view(-1, 1)
            _, _, _, val_pred = model(data_feature, adj1, val_x)
            val_pred = torch.sigmoid(val_pred)
            auc, aupr, _ = Evaluation(val_y, val_pred)
            print(f'[Train] Epoch {epoch+1}/{epochs} loss: {running_loss:.5f} val-AUC: {auc:.4f} val-AUPR: {aupr:.4f}')
            if auc > best_auc:
                best_auc = auc

    print(f'[Train] Best val-AUC: {best_auc:.4f}')
    return best_auc


def load_dataset(data_name, net_scale, net_type, device, sample):
    """Load expression data, TF set, and train/val/test splits."""
    bench_dir = f'Benchmark Datasets/{net_type} Dataset'
    data_dir = f'Data/{net_type}'

    expr_file = f'{bench_dir}/{data_name}/TFs+{net_scale}/BL--ExpressionData.csv'
    tf_file = f'{bench_dir}/{data_name}/TFs+{net_scale}/TF.csv'
    train_file = f'{data_dir}/{data_name} {net_scale}/{sample}/Train_set.csv'
    test_file = f'{data_dir}/{data_name} {net_scale}/{sample}/Test_set.csv'
    val_file = f'{data_dir}/{data_name} {net_scale}/{sample}/Validation_set.csv'

    print(f'Loading data: {bench_dir}/{data_name}/TFs+{net_scale}')

    # Expression data
    expr_data = pd.read_csv(expr_file, index_col=0)
    loader = load_data(expr_data, normalize=True)
    data_feature = loader.exp_data()
    print(f'Feature shape: {data_feature.shape}')

    # TF set
    tf_df = pd.read_csv(tf_file, index_col=0)
    tf_set = set(tf_df['index'].tolist())
    print(f'TF set size: {len(tf_set)}')

    # Split data (handle optional unnamed index column)
    has_unnamed_index = True
    try:
        with open(train_file, 'r') as f:
            header = f.readline()
        if header.startswith('TF,'):
            has_unnamed_index = False
    except Exception:
        pass

    if has_unnamed_index:
        train_data_raw = pd.read_csv(train_file, index_col=0)
        test_data_raw = pd.read_csv(test_file, index_col=0)
        val_data_raw = pd.read_csv(val_file, index_col=0)
    else:
        train_data_raw = pd.read_csv(train_file)
        test_data_raw = pd.read_csv(test_file)
        val_data_raw = pd.read_csv(val_file)

    train_data = train_data_raw.values
    test_data = test_data_raw.values
    val_data = val_data_raw.values

    # Build adjacency from positive training edges
    adj_build = sp.dok_matrix((data_feature.shape[0], data_feature.shape[0]), dtype=np.float32)
    num_genes = data_feature.shape[0]
    skipped = 0
    for row in train_data:
        tf_id, target_id, lbl = int(row[0]), int(row[1]), int(row[2])
        if tf_id >= num_genes or target_id >= num_genes:
            skipped += 1
            continue
        if lbl == 1:
            adj_build[tf_id, target_id] = 1.0
            adj_build[target_id, tf_id] = 1.0
    if skipped > 0:
        print(f'WARNING: skipped {skipped} edges with out-of-range gene IDs')
    adj_sparse = adj_build.todok()
    print(f'Adjacency built: {adj_sparse.nnz} edges')

    # Create datasets and loaders
    train_dataset = scRNADataset(train_data, data_feature.shape[0], flag=False)
    test_dataset = scRNADataset(test_data, data_feature.shape[0], flag=False)
    val_dataset = scRNADataset(val_data, data_feature.shape[0], flag=False)

    train_load = DataLoader(train_dataset, batch_size=256, shuffle=True)
    test_load = DataLoader(test_dataset, batch_size=256, shuffle=False)
    val_load = DataLoader(val_dataset, batch_size=256, shuffle=False)

    print(f'Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}')

    data_feature_t = torch.from_numpy(data_feature).to(device)
    return data_feature_t, adj_sparse, train_load, test_load, val_load, tf_set


def build_aug_adj(data_feature_np, adj_sparse, tf_set, aug_type):
    """Build augmented adjacency views."""
    adj_np = adj_sparse.tocoo()
    edge_index = np.vstack([adj_np.row, adj_np.col])

    if aug_type == 'tf_aware':
        aug = TFAwareEdgeRemoving(
            tf_nodes=tf_set,
            pe_TF_to_nonTF=P1,
            pe_nonTF_to_nonTF=PE_NON_TF_TO_NON_TF,
            pe_nonTF_to_TF=P4,
            pe_TF_to_TF=PE_TF_TO_TF
        )
    elif aug_type == 'random':
        aug = EdgeRemoving(pe=0.2)
    else:
        raise ValueError(f'Unknown aug_type: {aug_type}')

    _, new_edge_index, _ = aug(data_feature_np, edge_index)
    num_genes = data_feature_np.shape[0]
    new_adj = sp.dok_matrix((num_genes, num_genes), dtype=np.float32)
    if new_edge_index.shape[1] > 0:
        for i in range(new_edge_index.shape[1]):
            new_adj[new_edge_index[0, i], new_edge_index[1, i]] = 1.0
    return new_adj.todok()


def main():
    parser = argparse.ArgumentParser(description='GRNLink minimal inference')
    parser.add_argument('--data_name', type=str, required=True,
                        choices=['hESC', 'hHEP', 'mDC', 'mESC', 'mHSC-E', 'mHSC-GM', 'mHSC-L'],
                        help='Dataset name (cell type)')
    parser.add_argument('--net_type', type=str, required=True,
                        choices=['Specific', 'Non-Specific', 'STRING'],
                        help='Network type')
    parser.add_argument('--net_scale', type=int, required=True, choices=[500, 1000],
                        help='Number of TFs (500 or 1000)')
    parser.add_argument('--sample', type=str, required=True,
                        choices=['sample1', 'sample2', 'sample3', 'sample4', 'sample5'],
                        help='Data split sample')
    parser.add_argument('--seed', type=int, required=True, help='Random seed')
    parser.add_argument('--device', type=str, default='cuda:0', help='Device (cuda:0 or cpu)')
    args = parser.parse_args()

    # Set seeds
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')
    print(f'Config: {args.net_type} TFs+{args.net_scale} {args.data_name} seed={args.seed} sample={args.sample}')

    # Load data
    data_feature_t, adj_sparse, train_load, test_load, val_load, tf_set = load_dataset(
        args.data_name, args.net_scale, args.net_type, device, args.sample
    )
    data_feature_np = data_feature_t.cpu().numpy()
    adj_orig = adj2sparse_tensor(adj_sparse).to(device)

    # Build augmented views
    print('Building augmented views...')
    adj_aug1_sparse = build_aug_adj(data_feature_np, adj_sparse, tf_set, 'tf_aware')
    adj_aug1 = adj2sparse_tensor(adj_aug1_sparse).to(device)
    adj_aug2_sparse = build_aug_adj(data_feature_np, adj_sparse, tf_set, 'random')
    adj_aug2 = adj2sparse_tensor(adj_aug2_sparse).to(device)

    # Initialize model
    model = GRNLink(
        input_dim=data_feature_t.shape[1],
        hidden1_dim=HIDDEN1_DIM,
        hidden2_dim=HIDDEN2_DIM,
        hidden3_dim=HIDDEN3_DIM,
        output_dim=OUTPUT_DIM,
        num_head1=NUM_HEAD1,
        num_head2=NUM_HEAD2,
        alpha=ALPHA,
        device=device,
        type='dot',
        reduction='mean',
        jko_mode='concat',
        dual_head=True
    ).to(device)

    # Stage 1: Pre-training
    print(f'Pre-training ({PRE_EPOCHS} epochs)...')
    model = pretrain(data_feature_t, adj_orig, model, train_load, PRE_EPOCHS, device)

    # Stage 2: Main training with contrastive learning
    print(f'Main training ({EPOCHS} epochs)...')
    train_main(data_feature_t, adj_aug1, adj_aug2, model, train_load, val_load, EPOCHS, device)

    # Final evaluation on test set
    print('Evaluating on test set...')
    model.eval()
    with torch.no_grad():
        test_x, test_y = test_load.dataset[:]
        test_x = torch.from_numpy(test_x.astype(np.int64)).to(device)
        test_y = torch.from_numpy(test_y.astype(np.float32)).to(device).view(-1, 1)
        _, _, _, test_pred = model(data_feature_t, adj_orig, test_x)
        test_pred = torch.sigmoid(test_pred)
        auc, aupr, aupr_norm, ep, epr = Evaluation(test_y, test_pred, return_ep=True)

    print(f'\n{"="*60}')
    print(f'Final Results:')
    print(f'  AUC:  {auc:.4f}')
    print(f'  AUPR: {aupr:.4f}')
    print(f'  EP:   {ep:.4f}')
    print(f'  EPR:  {epr:.4f}')
    print(f'{"="*60}')


if __name__ == '__main__':
    main()