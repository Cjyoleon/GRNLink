"""
utils.py — Data loading, preprocessing, and evaluation utilities for GRNLink.
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score
import scipy.sparse as sp


class scRNADataset(Dataset):
    """Dataset for scRNA-seq edge prediction."""
    def __init__(self, train_set, num_gene, flag=False):
        super().__init__()
        self.train_set = train_set
        self.num_gene = num_gene
        self.flag = flag

    def __getitem__(self, idx):
        train_data = self.train_set[:, :2]
        train_label = self.train_set[:, -1]

        if self.flag:
            train_len = len(train_label)
            train_tan = np.zeros([train_len, 2])
            train_tan[:, 0] = 1 - train_label
            train_tan[:, 1] = train_label
            train_label = train_tan

        data = train_data[idx].astype(np.int64)
        label = train_label[idx].astype(np.float32)

        return data, label

    def __len__(self):
        return len(self.train_set)


class load_data:
    """Load and normalize expression data."""
    def __init__(self, data, normalize=True):
        self.data = data
        self.normalize = normalize

    def data_normalize(self, data):
        standard = StandardScaler()
        epr = standard.fit_transform(data.T)
        return epr.T

    def exp_data(self):
        data_feature = self.data.values
        if self.normalize:
            data_feature = self.data_normalize(data_feature)
        data_feature = data_feature.astype(np.float32)
        return data_feature


def adj2sparse_tensor(adj):
    """Convert scipy sparse matrix to PyTorch sparse tensor."""
    coo = adj.tocoo()
    values = coo.data
    indices = np.vstack((coo.row, coo.col))
    i = torch.LongTensor(indices)
    v = torch.from_numpy(values).float()
    adj_sp_tensor = torch.sparse_coo_tensor(i, v, coo.shape)
    return adj_sp_tensor


def early_precision(y_true, y_score, k=None):
    """
    Compute Early Precision (EP@k) and EPR (BEELINE metrics).

    Args:
        y_true: ground truth labels
        y_score: predicted scores
        k: number of top predictions (default: total positive edges)

    Returns:
        ep: precision@k
        epr: ep / edge_density (relative to random baseline)
    """
    y_s = y_score.cpu().detach().numpy().flatten()
    y_t = y_true.cpu().numpy().flatten().astype(int)

    if k is None:
        k = int(y_t.sum())

    sorted_idx = np.argsort(y_s)[::-1]
    top_k_idx = sorted_idx[:k]

    tp_in_topk = y_t[top_k_idx].sum()
    ep = tp_in_topk / k

    edge_density = y_t.sum() / len(y_t)
    epr = ep / edge_density if edge_density > 0 else 0.0

    return ep, epr


def Evaluation(y_true, y_pred, flag=False, return_ep=False):
    """
    Evaluate model predictions.

    Args:
        y_true: ground truth labels
        y_pred: predicted probabilities
        flag: if True, use last column of y_pred as score
        return_ep: if True, also return EP and EPR

    Returns:
        AUC, AUPR, AUPR_normalized [, EP, EPR]
    """
    if flag:
        y_p = y_pred[:, -1]
        y_p = y_p.cpu().detach().numpy()
        y_p = y_p.flatten()
    else:
        y_p = y_pred.cpu().detach().numpy()
        y_p = y_p.flatten()

    y_t = y_true.cpu().numpy().flatten().astype(int)

    AUC = roc_auc_score(y_true=y_t, y_score=y_p)
    AUPR = average_precision_score(y_true=y_t, y_score=y_p)
    AUPR_norm = AUPR / np.mean(y_t)

    if return_ep:
        ep, epr = early_precision(y_true, y_pred, k=None)
        return AUC, AUPR, AUPR_norm, ep, epr

    return AUC, AUPR, AUPR_norm