"""
augmentors.py — Data augmentation operators for GRNLink.

TFAwareEdgeRemoving: Biology-inspired edge removal (simulates TF knockdown).
EdgeRemoving: Random edge removal (uniform augmentation view).
"""

import numpy as np


class EdgeRemoving:
    """Random edge removal with uniform probability."""
    def __init__(self, pe=0.2):
        self.pe = pe

    def __call__(self, x, edge_index, edge_weight=None):
        if edge_weight is not None:
            raise ValueError("EdgeRemoving does not support edge_weight yet")
        num_edges = edge_index.shape[1]
        keep_mask = np.random.rand(num_edges) > self.pe
        keep_indices = np.where(keep_mask)[0]
        new_edge_index = edge_index[:, keep_indices]
        return x, new_edge_index, None


class TFAwareEdgeRemoving:
    """
    Biology-inspired edge removal strategy.

    Inspired by TF knockdown experiments: preferentially remove TF→nonTF edges
    (regulatory edges), conservatively keep nonTF→TF edges (TF is regulated).

    Edge categories and removal probabilities:
        - TF→nonTF:    regulatory edges, highest removal (pe_TF_to_nonTF)
        - nonTF→nonTF: secondary removal (pe_nonTF_to_nonTF)
        - nonTF→TF:    conserved (pe_nonTF_to_TF)
        - TF→TF:       moderate removal (pe_TF_to_TF)
    """
    def __init__(self, tf_nodes,
                 pe_TF_to_nonTF=0.35,
                 pe_nonTF_to_nonTF=0.20,
                 pe_nonTF_to_TF=0.10,
                 pe_TF_to_TF=0.20):
        self.tf_nodes = set(tf_nodes)
        self.pe_TF_to_nonTF = pe_TF_to_nonTF
        self.pe_nonTF_to_nonTF = pe_nonTF_to_nonTF
        self.pe_nonTF_to_TF = pe_nonTF_to_TF
        self.pe_TF_to_TF = pe_TF_to_TF

    def __call__(self, x, edge_index, edge_weight=None):
        if edge_weight is not None:
            raise ValueError("TFAwareEdgeRemoving does not support edge_weight yet")

        # Handle both numpy array and torch tensor
        if isinstance(edge_index, np.ndarray):
            src_nodes = edge_index[0]
            tgt_nodes = edge_index[1]
        else:
            src_nodes = edge_index[0].numpy()
            tgt_nodes = edge_index[1].numpy()
        num_edges = edge_index.shape[1]

        # Assign removal probability to each edge
        remove_probs = np.ones(num_edges)
        for i in range(num_edges):
            src, tgt = src_nodes[i], tgt_nodes[i]
            src_is_TF = src in self.tf_nodes
            tgt_is_TF = tgt in self.tf_nodes

            if src_is_TF and not tgt_is_TF:
                remove_probs[i] = self.pe_TF_to_nonTF
            elif not src_is_TF and not tgt_is_TF:
                remove_probs[i] = self.pe_nonTF_to_nonTF
            elif not src_is_TF and tgt_is_TF:
                remove_probs[i] = self.pe_nonTF_to_TF
            else:  # src_is_TF and tgt_is_TF
                remove_probs[i] = self.pe_TF_to_TF

        keep_mask = np.random.rand(num_edges) > remove_probs
        keep_indices = np.where(keep_mask)[0]
        new_edge_index = edge_index[:, keep_indices]

        return x, new_edge_index, None